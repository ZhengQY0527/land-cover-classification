"""Paired 100-epoch adaptation of the last ViT block from the robust R checkpoint."""
import argparse
import hashlib
import json
import math
import random
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from audit_project import CLASSES, Images, RESULTS, ROOT, paired_views
from models import Classifier

OUT = RESULTS/'consensus_42'
SOURCE = RESULTS/'distance_42/control.pt'
ARMS = ('standard','consensus')
EPOCHS = 100
VIEWS = ('clean','texture8','texture16','mean8','noise8')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def save(data, path):
    tmp=path.with_suffix('.tmp')
    torch.save(data,tmp)
    tmp.replace(path)


def load_source(manifest,source=SOURCE):
    checkpoint=torch.load(source,map_location='cpu',weights_only=True)
    if checkpoint['manifest']!=manifest:
        raise ValueError('Source weights and image split differ')
    model=Classifier('consensus',num_classes=checkpoint['state']['head.1.weight'].shape[0])
    missing,extra=model.load_state_dict(checkpoint['state'],strict=False)
    if missing!=['layers.3.consensus_mix'] or extra:
        raise ValueError('Incompatible pretrained weights')
    return model.eval().to(DEVICE)


def predict_cache(model,features):
    return model.head(model.layers[-1].decode(features))


def split_pools(ds):
    return {c:sorted((i for i,p in enumerate(ds.paths) if Path(p).parent.name!=c),
                     key=ds.paths.__getitem__) for c in ds.info['classes']}


@torch.no_grad()
def validation_cache(model,info):
    ds=Images(ROOT/'data',info,'val')
    pools=split_pools(ds)
    cache={name:[] for name in VIEWS}
    labels=[]
    for x,y,paths in DataLoader(ds,batch_size=64):
        x=x.to(DEVICE)
        labels.append(y)
        cache['clean'].append(model(x,return_attention_cache=True))
        for fill,k,view,_ in paired_views(paths,x,ds,pools):
            key=f'{fill}{k}'
            if key in cache:
                cache[key].append(model(view,return_attention_cache=True))
    return {key:torch.cat(value) for key,value in cache.items()},torch.cat(labels).to(DEVICE)


@torch.no_grad()
def training_cache(model,info):
    # One shared seeded rotation/reflection per training image, reused across arms.
    ds=Images(ROOT/'data',info,'train')
    batches=list(DataLoader(ds,batch_size=128))
    pixels=torch.cat([x for x,_,_ in batches])
    labels=torch.cat([y for _,y,_ in batches])
    del batches
    rng=np.random.default_rng(42)
    pools={i:np.flatnonzero(labels.numpy()!=i) for i in range(len(info['classes']))}
    cached,donors=[],[]
    for view in ('clean','texture_small','texture_large_a','texture_large_b','mean_noise'):
        features=[]; donor_ids=[]
        for start in range(0,len(labels),64):
            x=pixels[start:start+64].to(DEVICE)
            truth=labels[start:start+64]
            if view!='clean':
                pick=np.array([rng.choice(pools[i]) for i in truth.tolist()])
                replacement=pixels[pick].to(DEVICE)
                donor_ids.append(labels[pick])
                low,high=(25,37) if 'large' in view else (14,30)
                h,w=rng.integers(low,high,size=(2,len(x)))
                r=rng.integers(0,65-h); c=rng.integers(0,65-w)
                row,col,height,width=torch.as_tensor(np.stack([r,c,h,w]),device=DEVICE)[:,:,None,None]
                axis=torch.arange(64,device=DEVICE)
                mask=((axis[:,None]>=row)&(axis[:,None]<row+height)&(axis>=col)&(axis<col+width))
                if view=='mean_noise':
                    noise=torch.from_numpy(rng.standard_normal(tuple(x.shape),dtype=np.float32)).to(DEVICE)*.6
                    kind=torch.tensor(rng.integers(2,size=len(x)),device=DEVICE)
                    replacement=noise*kind[:,None,None,None]
                x=torch.where(mask[:,None],replacement,x)
            features.append(model(x,return_attention_cache=True))
        cached.append(torch.cat(features))
        donors.append(torch.cat(donor_ids).to(DEVICE) if donor_ids else labels.to(DEVICE))
        print('Encoded training view',view,flush=True)
    return torch.stack(cached),torch.stack(donors),labels.to(DEVICE)


@torch.no_grad()
def validation(model,cache,truth,focus_pairs=None):
    row={}
    for key,features in cache.items():
        pred=predict_cache(model,features).argmax(1)
        row[key]=int((pred==truth).sum())
        if key=='clean':
            pairs=focus_pairs or [(CLASSES.index('HerbaceousVegetation'),CLASSES.index('PermanentCrop'))]
            row['focus_swaps' if focus_pairs else 'veg_swaps']=sum(int((((truth==a)&(pred==b))|((truth==b)&(pred==a))).sum()) for a,b in pairs)
    row['score']=(.40*row['texture16']+.30*row['texture8']+.15*row['mean8']+.15*row['noise8'])/len(truth)
    return row


def acceptable(row,base,n=4050):
    clean,veg,other=[round(count*n/4050) for count in (8,3,30)]
    pair_key='focus_swaps' if 'focus_swaps' in base else 'veg_swaps'
    return (row['clean']>=base['clean']-clean and row[pair_key]<=base[pair_key]+veg
            and min(row[k]-base[k] for k in ('mean8','noise8'))>=-other)


@torch.no_grad()
def select_for_inference(val,yval,manifest,source=SOURCE,out=OUT,arms=ARMS,focus_pairs=None):
    """Validation-only post-training check, identical fractions for both final epochs."""
    original=load_source(manifest,source)
    initial=validation(original,val,yval,focus_pairs)
    final=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
    if final['epoch']!=EPOCHS or final['config']['manifest']!=manifest:
        raise ValueError('Expected completed training on the current split')
    log=[]; winner='R'; score=initial['score']
    for name in arms:
        model=load_source(manifest,source)
        endpoint=torch.load(out/f'{name}.pt',map_location='cpu',weights_only=True)
        best_row=endpoint['validation']
        endpoint['fraction']=1.
        endpoint['origin']='best_eligible_epoch'
        log.append(dict(arm=name,epoch=endpoint['epoch'],fraction=1.,origin=endpoint['origin'],eligible=True,**best_row))
        base=original.state_dict()
        for fraction in (.25,.5,.75,1.):
            # Only parameters adapted during training differ, all trunk tensors stay identical.
            for key,dest in model.state_dict().items():
                if key.startswith(('layers.3.attention.out_proj.','layers.3.norm2.','layers.3.mlp.','head.','layers.3.consensus_mix')):
                    dest.copy_(torch.lerp(base[key],final['models'][name][key].to(DEVICE),fraction))
            row=validation(model,val,yval,focus_pairs)
            if focus_pairs and name=='consensus' and fraction==.75:
                save(dict(state=model.state_dict(),group='consensus',epoch=EPOCHS,fraction=fraction,
                          manifest=manifest,validation=row),out/'consensus_prior.pt')
            ok=acceptable(row,initial,len(yval))
            log.append(dict(arm=name,epoch=EPOCHS,fraction=fraction,origin='final_interpolation',eligible=ok,**row))
            if ok and (row['score'],row['clean'])>(best_row['score'],best_row['clean']):
                best_row=row
                state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                if name=='standard':
                    del state['layers.3.consensus_mix']
                endpoint=dict(state=state,group='cls_only' if name=='standard' else 'consensus',epoch=EPOCHS,
                              fraction=fraction,validation=row,manifest=manifest,origin='final_interpolation')
        save(endpoint,out/f'{name}_validated.pt')
        if best_row['score']>=score+.002:
            winner=name; score=best_row['score']
    pd.DataFrame(log).to_csv(out/'interpolation.csv',index=False)
    (out/'deployment_selection.json').write_text(json.dumps(dict(selected=winner,validation_score=score),indent=2),encoding='utf8')
    print('Locked for test:',winner,score,flush=True)


def make_optimizer(model,name):
    model.requires_grad_(False)
    last=model.layers[-1]
    trainable=[]
    for module in (last.attention.out_proj,last.norm2,last.mlp,model.head):
        module.requires_grad_(True)
        trainable.extend(module.parameters())
    groups=[dict(params=trainable,lr=.0001)]
    if name=='consensus':
        last.consensus_mix.requires_grad_(True)
        groups.append(dict(params=[last.consensus_mix],lr=.003,weight_decay=0.))
    return torch.optim.AdamW(groups,weight_decay=.01)


def fit_epoch(models,optimizers,data,epoch,teacher):
    cache,donors,truth=data
    rng=torch.Generator(device=DEVICE).manual_seed(4200+epoch)
    permutation=torch.randperm(len(truth),device=DEVICE,generator=rng)
    factor=.15+.85*(1+math.cos(math.pi*(epoch-1)/(EPOCHS-1)))/2
    for optimizer in optimizers.values():
        for group,rate in zip(optimizer.param_groups,(.0001,.003)):
            group['lr']=rate*factor
    for ids in permutation.split(384):
        views=torch.randint(1,len(cache),(len(ids),),device=DEVICE,generator=rng)
        batch=torch.cat([cache[0,ids],cache[views,ids]])
        y=truth[ids]
        soft=teacher[ids].repeat(2,1)
        for name,model in models.items():
            logits=predict_cache(model,batch)
            loss=F.cross_entropy(logits,y.repeat(2))
            loss+=.35*4*F.kl_div((logits/2).log_softmax(1),soft,reduction='batchmean')
            occ=logits[len(y):]
            gap=(occ.gather(1,donors[views,ids,None]).flatten()-occ.gather(1,y[:,None]).flatten())
            is_texture=views!=4
            loss+=.2*(F.softplus(gap+1)*is_texture).sum()/is_texture.sum().clamp_min(1)
            optimizer=optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group['params']],1.)
            optimizer.step()
            with torch.no_grad():
                model.layers[-1].consensus_mix.clamp_(0,1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--select-only',action='store_true',help='Validate final interpolation from a completed run')
    parser.add_argument('--results',type=Path,default=RESULTS)
    parser.add_argument('--standard-only',action='store_true',help='Reproduce the previously selected readout')
    args=parser.parse_args()
    out=args.results/'consensus_42'
    source=args.results/'distance_42/control.pt'
    arms=('standard',) if args.standard_only else ARMS
    out.mkdir(exist_ok=True)
    last=out/'last.pt'
    if not args.resume and not args.select_only and any(out.glob('*.pt')):
        raise SystemExit('Existing run: use --resume to continue it.')
    torch.set_num_threads(3); torch.manual_seed(42); random.seed(42)
    raw=(args.results/'manifest.json').read_bytes(); info=json.loads(raw)
    manifest=hashlib.sha256(raw).hexdigest()
    focus_pairs=[(info['classes'].index(a),info['classes'].index(b)) for family in info.get('focus_families',[])
                 for a,b in combinations(family,2)]
    if args.select_only:
        val,yval=validation_cache(load_source(manifest,source),info)
        select_for_inference(val,yval,manifest,source,out,arms,focus_pairs)
        return
    config={'seed':42,'epochs':EPOCHS,'views':list(VIEWS),'batch':384,'manifest':manifest,
            'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'selection':'clean loss <=8 images, paired vegetation errors <=+3, mean/noise losses <=30 images; score weights texture25/12.5,mean12.5,noise12.5 = .4,.3,.15,.15; require 0.20pp for additional complexity'}
    if args.standard_only or focus_pairs:
        config.update(arms=list(arms),validation_tolerances=[round(k*len(info['splits']['val'])/4050) for k in (8,3,30)])
        config['selection']='Tolerances in order: clean losses, additional focus-class swaps, mean/noise losses each. Score weights .4/.3/.15/.15 for texture25/texture12.5/mean12.5/noise12.5. Require +0.20pp versus R.'
        if focus_pairs: config['focus_families']=info['focus_families']
        else: config['selection']=config['selection'].replace('focus-class','vegetation')
    (out/'protocol.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    models={name:load_source(manifest,source) for name in arms}
    opt={n:make_optimizer(m,n) for n,m in models.items()}
    val,yval=validation_cache(models['standard'],info)
    initial=validation(models['standard'],val,yval,focus_pairs)
    data=training_cache(models['standard'],info)
    with torch.no_grad():
        teacher=(predict_cache(models['standard'],data[0][0])/2).softmax(1)
    baseline_key=(initial['score'],initial['clean'])
    best={n:baseline_key for n in arms}; rows=[]; first=0
    if args.resume and last.exists():
        state=torch.load(last,map_location=DEVICE,weights_only=True)
        if state['config']!=config: raise ValueError('Resume protocol mismatch')
        for name in arms:
            models[name].load_state_dict(state['models'][name])
            opt[name].load_state_dict(state['optimizers'][name])
        first=state['epoch']+1; best=state['best']; rows=state['history']
    for epoch in range(first,EPOCHS+1):
        if epoch:
            fit_epoch(models,opt,data,epoch,teacher)
        for name,m in models.items():
            row=validation(m,val,yval,focus_pairs)
            valid=acceptable(row,initial,len(yval)); key=(row['score'],row['clean'])
            rows.append(dict(epoch=epoch,arm=name,eligible=valid,**row))
            if (args.standard_only or focus_pairs) and name=='standard' and epoch==58:
                # The historical random-split experiment chose this epoch before the geographic replication.
                locked={k:v for k,v in m.state_dict().items() if k!='layers.3.consensus_mix'}
                save(dict(state=locked,group='cls_only',manifest=manifest,epoch=epoch,validation=row),
                     out/'standard_locked58.pt')
            if epoch==0 or (valid and key>best[name]):
                best[name]=key
                state=dict(m.state_dict())
                group='consensus'
                if name=='standard':
                    del state['layers.3.consensus_mix']
                    group='cls_only'
                save(dict(state=state,group=group,manifest=manifest,epoch=epoch,validation=row),out/f'{name}.pt')
        pd.DataFrame(rows).to_csv(out/'validation.csv',index=False)
        save(dict(epoch=epoch,config=config,best=best,history=rows,models={n:m.state_dict() for n,m in models.items()},
                  optimizers={n:o.state_dict() for n,o in opt.items()}),last)
        if epoch%5==0: print('epoch',epoch,'best val scores',best,flush=True)
    winner='R'
    score=baseline_key[0]
    for n in arms:
        if best[n][0]>=score+.002:
            winner=n;score=best[n][0]
    (out/'selection.json').write_text(json.dumps(dict(selected=winner,initial=initial,best=best),indent=2),encoding='utf8')
    print('Validation selection:',winner,flush=True)
    select_for_inference(val,yval,manifest,source,out,arms,focus_pairs)


if __name__=='__main__':
    main()
