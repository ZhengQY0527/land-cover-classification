"""Matched fine-tuning of fixed-resolution and hierarchical ViT backbones."""
import hashlib
import json
import random
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data import Images
from models import Classifier, DistanceEncoder
from patch_readout_trial import RESULTS, ROOT, block, masked

OUT = RESULTS / "hierarchy_42"


def corrupt(x, rng):
    n = len(x)
    # Half the batch gets arbitrary rectangular occlusion, half gets scattered patches.
    h = torch.randint(12, 28, (n, 1, 1), generator=rng)
    w = torch.randint(12, 28, (n, 1, 1), generator=rng)
    top = (torch.rand(n, 1, 1, generator=rng) * (65-h)).long()
    left = (torch.rand(n, 1, 1, generator=rng) * (65-w)).long()
    row = torch.arange(64).view(1,64,1)
    col = torch.arange(64).view(1,1,64)
    region = ((top<=row)&(row<top+h)&(left<=col)&(col<left+w)).cuda().unsqueeze(1)
    kind = torch.randint(3,(n,1,1,1),generator=rng).cuda()
    noise = torch.randn(x.shape,generator=rng).cuda()*.45
    fill = torch.where(kind==0, 0., torch.where(kind==1,noise,x.roll(1,0)))
    mixed = torch.where(region,fill,x)
    k = n//2
    mixed[k:] = masked(x[k:],torch.rand(n-k,64,generator=rng).cuda())
    return mixed


def main():
    import argparse
    parser = argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--regional", action="store_true")
    modes.add_argument("--distance", action="store_true")
    parser.add_argument("--results",type=Path,default=RESULTS)
    parser.add_argument("--matched-backbone",choices=["B","C"],help="Paired controls with a common data RNG after model construction")
    parser.add_argument("--control-only",action="store_true",help="Train only the original fixed-grid control")
    args=parser.parse_args()
    if args.matched_backbone and not args.control_only:
        parser.error("--matched-backbone requires --control-only")
    group=args.matched_backbone or "C"
    regional=args.regional
    results=args.results
    hierarchy=results/"hierarchy_42"
    dest=results/"distance_42" if args.distance else hierarchy
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(42)
    random.seed(42)
    raw=(results/"manifest.json").read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    info=json.loads(raw)
    teacher=Classifier(group,num_classes=len(info['classes'])).cuda().eval()
    base=torch.load(results/f"{group}_42/best.pt",map_location="cpu",weights_only=True)
    source=hierarchy/"control.pt" if args.distance else results/"patch_readout_42/Q_full_step.pt"
    init=torch.load(source,map_location="cpu",weights_only=True)
    assert init["manifest"]==base["manifest"]==digest
    teacher.load_state_dict(base["state"])
    runs=[("regional","regional")] if regional else [("control","C"),("pyramid","pyramid")]
    if args.distance:
        runs=[("control","C"),("distance","distance")]
    if args.control_only:
        if regional: raise ValueError("--control-only cannot select the regional branch")
        runs=[("control",group)]
    models={name:Classifier(group,num_classes=len(info['classes'])).cuda().eval() for name,group in runs}
    if "distance" in models:
        # Retain the full last layer during this paired trial. export_distance.py
        # verifies forward equivalence before saving the single-query version.
        models["distance"].layers[-1]=DistanceEncoder(128).cuda().eval()
    optim={}
    for n,m in models.items():
        missing,extra=m.load_state_dict(init["state"],strict=n!="distance")
        assert not extra and all(k.endswith(".distance_bias") for k in missing)
        rest=[p for k,p in m.named_parameters() if not k.endswith(".distance_bias")]
        groups=[dict(params=rest)]
        if n=="distance":
            groups.append(dict(params=[p for k,p in m.named_parameters() if k.endswith(".distance_bias")],lr=.002,weight_decay=0.))
        optim[n]=torch.optim.AdamW(groups,lr=3e-5,weight_decay=.01)
    cached={}
    if args.matched_backbone: torch.manual_seed(42)
    for split in ("train","val"):
        pieces=[]
        mask_rng=torch.Generator().manual_seed(42)
        with torch.no_grad():
            for x,y,_ in DataLoader(Images(ROOT/"data",info,split),batch_size=64):
                x=x.cuda()
                views=x if split=="train" else torch.cat([x,block(x,mask_rng)])
                pieces.append((views.half().cpu(),y,teacher(x).cpu()))
        cached[split]=[torch.cat(s) for s in zip(*pieces)]
    x,y,targets=cached["train"]
    vi,vy,_=cached["val"]
    is_clean=torch.cat([torch.arange(2).repeat_interleave(min(64,len(vy)-k))==0 for k in range(0,len(vy),64)])
    rng=torch.Generator().manual_seed(42)
    best={n:(-1,-1) for n in models}
    history=[]
    for epoch in range(4):
        if epoch:
            for ix in torch.randperm(len(y),generator=rng).split(64):
                clean=x[ix].cuda().float()
                inp=torch.cat([clean,corrupt(clean,rng)])
                truth=y[ix].cuda().repeat(2)
                soft=(targets[ix].cuda()/2).softmax(1).repeat(2,1)
                for n,m in models.items():
                    pred=m(inp)
                    loss=F.cross_entropy(pred,truth)+2*F.kl_div((pred/2).log_softmax(1),soft,reduction="batchmean")
                    optim[n].zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                    optim[n].step()
        with torch.no_grad():
            for n,m in models.items():
                p=torch.cat([m(part.cuda().float()).argmax(1).cpu() for part in vi.split(64)])
                a=int((p[is_clean]==vy).sum())
                b=int((p[~is_clean]==vy).sum())
                key=(a+b,a)
                history.append([epoch,n,a,b])
                if key>best[n]:
                    best[n]=key
                    temp=dest/f"{n}.tmp"
                    torch.save(dict(state=m.state_dict(),group=m.group,epoch=epoch,manifest=digest),temp)
                    temp.replace(dest/f"{n}.pt")
                print(n,epoch,a,b,flush=True)
        file="validation_regional.csv" if regional else "validation.csv"
        pd.DataFrame(history,columns=["epoch","group","clean_hits","block_hits"]).to_csv(dest/file,index=False)


if __name__=="__main__":
    main()
