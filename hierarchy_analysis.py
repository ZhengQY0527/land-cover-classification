"""Paired error analysis, own-attention interventions and inference timing."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest
import torch
from torch.utils.data import DataLoader, Subset
from data import Images, CLASSES
from hierarchy_trial import ROOT, RESULTS, OUT, Classifier, masked


@torch.inference_mode()
def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--distance",action="store_true")
    distance=parser.parse_args().distance
    dest=RESULTS/"distance_42" if distance else OUT
    selected="distance" if distance else json.loads((dest/"selection.json").read_text())["group"]
    prefix="distance" if distance else "hierarchy"
    df=pd.read_csv(dest/f"{prefix}_predictions.csv")
    paired=[]
    for mode,part in df[df.condition!="random"].groupby("condition"):
        p=part.pivot(index=["path","truth"],columns="group",values="prediction").reset_index()
        a=p.control==p.truth
        b=p[selected]==p.truth
        up,down=int((~a&b).sum()),int((a&~b).sum())
        paired.append((mode,up,down,binomtest(up,up+down).pvalue if up+down else 1.))
    pd.DataFrame(paired,columns=["condition","corrected","new_errors","paired_p"]).to_csv(dest/"paired.csv",index=False)
    info=json.loads((RESULTS/"manifest.json").read_bytes())
    ds=Images(ROOT/"data",info,"test")
    focus=set(pd.read_csv(RESULTS/"occlusion_42.csv").path)
    indices=[i for i,p in enumerate(ds.paths) if p in focus]
    model=Classifier(selected).cuda().eval()
    checkpoint="distance_inference.pt" if distance else f"{selected}.pt"
    model.load_state_dict(torch.load(dest/checkpoint,weights_only=True)["state"])
    rows=[]
    sample_maps={}
    for x,y,paths in DataLoader(Subset(ds,indices),batch_size=32):
        x=x.cuda()
        logits,attention=model(x,explain=True)
        assert attention.shape==(len(y),64) and torch.isfinite(attention).all()
        high=model(masked(x,attention)).argmax(1).tolist()
        low=model(masked(x,attention,False)).argmax(1).tolist()
        orig=logits.argmax(1).tolist()
        for i,path in enumerate(paths):
            rows.append([path,int(y[i]),orig[i],high[i],low[i]])
            if orig[i]==y[i] and high[i]!=y[i] and low[i]==y[i] and int(y[i]) not in sample_maps:
                sample_maps[int(y[i])]=dict(path=path,truth=int(y[i]),clean=orig[i],high=high[i],low=low[i],
                    attention=attention[i].tolist(),high_indices=attention[i].topk(8).indices.tolist())
    pd.DataFrame(rows,columns=["path","truth","clean","high","low"]).to_csv(dest/"own_attention.csv",index=False)
    (dest/"examples.json").write_text(json.dumps(sample_maps,indent=2))
    control=Classifier("C").cuda().eval()
    control.load_state_dict(torch.load(dest/"control.pt",weights_only=True)["state"])
    benchmark=[("control",control),(selected,model)]
    if distance:
        lean=Classifier("cls_only").cuda().eval()
        lean.load_state_dict(control.state_dict())
        benchmark.append(("cls_only",lean))
    timing=[]
    for bs in (1,32):
        x=torch.zeros(bs,3,64,64,device="cuda")
        for _,m in benchmark:
            for _ in range(20):m(x)
        for rep in range(8):
            models=benchmark[rep%len(benchmark):]+benchmark[:rep%len(benchmark)]
            for g,m in models:
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(30):m(x)
                end.record()
                end.synchronize()
                timing.append([g,bs,rep,start.elapsed_time(end)/30])
    pd.DataFrame(timing,columns=["group","batch","repeat","ms_per_batch"]).to_csv(dest/"latency.csv",index=False)


if __name__=="__main__":
    main()
