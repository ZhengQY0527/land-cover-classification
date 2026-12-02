"""Evaluate locked validation checkpoints with paired input images, masks and donors."""
import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix,f1_score
from torch.utils.data import DataLoader

from audit_analysis import paired
from audit_project import FOCUS,path_rng,paired_views
from consensus_trial import CLASSES,DEVICE,Images,OUT,RESULTS,ROOT,SOURCE,VIEWS,split_pools
from models import Classifier


def locked_models(digest):
    models={}; saved={}
    for name,path in [('R',SOURCE),('standard',OUT/'standard_validated.pt'),('consensus',OUT/'consensus_validated.pt')]:
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck['manifest']!=digest:
            raise ValueError('Checkpoint split mismatch')
        model=Classifier(ck.get('group','C'))
        model.load_state_dict(ck['state'])
        models[name]=model.to(DEVICE).eval()
        saved[name]=dict(epoch=ck['epoch'],fraction=ck.get('fraction',1.),origin=ck.get('origin','previous_trial'),
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         parameters=sum(p.numel() for p in model.parameters()))
    saved['consensus']['mix']=models['consensus'].layers[-1].consensus_mix.tolist()
    disabled=deepcopy(models['consensus'])
    disabled.layers[-1].consensus_mix.zero_()
    models['gate_off']=disabled
    (OUT/'checkpoints.json').write_text(json.dumps(saved,indent=2),encoding='utf8')
    return models


def feather(texture,clean,boxes):
    axis=torch.arange(64,device=DEVICE)
    r,c,h,w=torch.tensor([b[2:6] for b in boxes],device=DEVICE).T[:,:,None,None]
    vertical=torch.minimum(axis[:,None]-r+1,r+h-axis[:,None])
    horizontal=torch.minimum(axis-c+1,c+w-axis)
    alpha=(torch.minimum(vertical,horizontal).clamp(0,5)/5).unsqueeze(1)
    return clean+alpha*(texture-clean)


def collect(models,ds,split,out=OUT):
    pools=split_pools(ds)
    focus=set().union(*ds.info['focus_families']) if ds.info.get('focus_families') else FOCUS
    rows=[]; attention=[]
    for x,y,paths in DataLoader(ds,batch_size=64):
        x=x.to(DEVICE)
        def record(key,view):
            for name,m in models.items():
                pred=m(view).argmax(1).tolist()
                rows.extend(zip(paths,y.tolist(),[name]*len(y),[key]*len(y),pred))
        record('clean',x)
        for fill,k,view,geometry in paired_views(paths,x,ds,pools):
            if geometry:
                boxes=[b for b in geometry if b[1]==16]
            key=f'{fill}{k}'
            if split=='test' or key in VIEWS:
                record(key,view)
            if key=='texture16' and split=='test':
                record('feather16',feather(view,x,boxes))
        ids=[i for i,p in enumerate(paths) if Path(p).parent.name in focus]
        if split=='test' and ids:
            subset=x[ids]
            ranks=torch.tensor(np.stack([path_rng(paths[i],'rank').random(64) for i in ids]),device=DEVICE)
            rollout_arms=('A','B','C','R','standard','consensus','fixed58') if ds.info.get('focus_families') else ('R','standard','consensus','fixed58')
            for name in (n for n in models if n in rollout_arms):
                m=models[name]
                if name=='B':
                    with torch.inference_mode(False),torch.enable_grad():
                        with torch.no_grad():
                            grid=m.project(m.local(subset.clone()))
                        grid.requires_grad_()
                        logits=deepcopy(m.head).requires_grad_(False)(grid.mean((2,3)))
                        grad,=torch.autograd.grad(logits.max(1).values.sum(),grid)
                        rollout=(grid.detach()*grad.mean((2,3),keepdim=True)).sum(1).relu().flatten(1)
                else:
                    logits,rollout=m(subset,explain=True)
                if not torch.isfinite(rollout).all() or (rollout<0).any():
                    raise ValueError('Invalid attention rollout')
                for method,rank in [('high',rollout),('low',-rollout),('random',ranks)]:
                    if name=='B' and method!='random':
                        order=rollout.argsort(dim=1,stable=True)
                        indices=order[:,-8:] if method=='high' else order[:,:8]
                    else:
                        indices=rank.topk(8).indices
                    mask=torch.zeros_like(rank,dtype=torch.bool).scatter_(1,indices,True)
                    mask=mask.reshape(-1,1,8,8).repeat_interleave(8,2).repeat_interleave(8,3)
                    pred=m(subset.masked_fill(mask,0)).argmax(1).tolist()
                    attention.extend(zip([paths[i] for i in ids],y[ids].tolist(),[name]*len(ids),[method]*len(ids),pred))
    frame=pd.DataFrame(rows,columns=['path','truth','arm','view','prediction'])
    if frame.duplicated(['path','arm','view']).any() or not (frame.groupby(['arm','view']).size()==len(ds)).all():
        raise ValueError('Unpaired inference rows')
    frame.to_csv(out/f'{split}_predictions.csv.gz',index=False)
    if split=='test':
        a=pd.DataFrame(attention,columns=['path','truth','arm','mask','prediction'])
        a['correct']=a.truth==a.prediction
        a.to_csv(out/'attention_images.csv.gz',index=False)
        a.groupby(['arm','mask']).correct.agg(['size','sum','mean']).to_csv(out/'attention.csv')
    return frame


def summarise(frame,ds):
    donor_pools=split_pools(ds)
    categories={p:CLASSES.index(Path(p).parent.name) for p in ds.paths}
    def donor_class(p):
        pool=donor_pools[Path(p).parent.name]
        i=pool[path_rng(p,'donor').integers(len(pool))]
        return categories[ds.paths[i]]
    donor={p:donor_class(p) for p in ds.paths}
    rows=[]; effects=[]; conf=[]
    a,b=CLASSES.index('PermanentCrop'),CLASSES.index('HerbaceousVegetation')
    for view,part in frame.groupby('view'):
        wide=part.pivot(index=['path','truth'],columns='arm',values='prediction')
        y=wide.index.get_level_values('truth').to_numpy()
        tags=wide.index.get_level_values('path').map(donor).to_numpy()
        for name,pr in wide.items():
            correct=pr.to_numpy()==y
            donor_hits=int((pr==tags).sum()) if view.startswith(('texture','feather')) else None
            matrix=confusion_matrix(y,pr,labels=range(10))
            rows.append([name,view,len(y),int(correct.sum()),correct.mean(),f1_score(y,pr,average='macro'),
                         donor_hits,int(matrix[a,b]),int(matrix[b,a])])
            conf.extend((name,view,CLASSES[i],CLASSES[j],int(matrix[i,j])) for i,j in np.ndindex(matrix.shape))
        for l,r in [('standard','R'),('consensus','R'),('consensus','standard'),('consensus','gate_off')]:
            effects.append([l,r,view,*paired(wide[l]==y,wide[r]==y,y)])
    scores=pd.DataFrame(rows,columns=['arm','view','n','hits','accuracy','macro_f1','donor_predictions','crop_to_herb','herb_to_crop'])
    scores.to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(effects,columns=['left','right','view','corrected','regressed','delta_pp','lo95_pp','hi95_pp']).to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(conf,columns=['arm','view','truth','prediction','count']).to_csv(OUT/'confusion.csv',index=False)
    return scores


def check_validation(frame):
    for arm in ('standard','consensus'):
        row=torch.load(OUT/f'{arm}_validated.pt',map_location='cpu',weights_only=True)['validation']
        for k in VIEWS:
            sub=frame[(frame.arm==arm)&(frame.view==k)]
            if (sub.truth==sub.prediction).sum()!=row[k]:
                raise ValueError(f'Image inference does not match cached selection: {arm} {k}')


def latency(models,ds):
    measured=[]
    rng=np.random.default_rng(42)
    for batch in [1,32]:
        x=torch.stack([ds[i][0] for i in range(batch)]).to(DEVICE)
        for rep in range(70):
            for name in rng.permutation(['R','standard','consensus']):
                if DEVICE.type=='cuda': torch.cuda.synchronize()
                start=time.perf_counter()
                models[name](x)
                if DEVICE.type=='cuda': torch.cuda.synchronize()
                if rep>=20:
                    measured.append([name,batch,rep-20,(time.perf_counter()-start)*1000])
    pd.DataFrame(measured,columns=['arm','batch','rep','ms']).to_csv(OUT/'latency.csv',index=False)


def draw(history,scores):
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    colors={'R':'#5e6972','standard':'#237bb8','consensus':'#18846a'}
    for n in ['standard','consensus']:
        s=history[history.arm==n]
        axes[0].plot(s.epoch,s.score*100,color=colors[n],label=n)
    axes[0].set(xlabel='Adaptation epoch',ylabel='Validation composite (%)')
    for n in colors:
        s=scores[scores.arm==n].set_index('view')
        axes[1].plot([0,6.25,12.5,25],s.loc[['clean','texture4','texture8','texture16'],'accuracy']*100,
                     'o-',color=colors[n],label=n)
    axes[1].set(xlabel='Other-class texture area (%)',ylabel='Test accuracy (%)',xticks=[0,6.25,12.5,25])
    for ax in axes:
        ax.grid(axis='y',alpha=.25); ax.legend(fontsize=8)
    fig.savefig(OUT/'validation_and_texture.png',dpi=180); plt.close(fig)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    raw=(RESULTS/'manifest.json').read_bytes()
    info=json.loads(raw)
    selected=json.loads((OUT/'deployment_selection.json').read_bytes())['selected']
    history=pd.read_csv(OUT/'validation.csv')
    if set(history.groupby('arm').epoch.max())!={100}: raise ValueError('Incomplete trial')
    models=locked_models(hashlib.sha256(raw).hexdigest())
    val=collect({k:models[k] for k in ('standard','consensus')},Images(ROOT/'data',info,'val'),'val')
    check_validation(val)
    ds=Images(ROOT/'data',info,'test')
    frame=collect(models,ds,'test')
    scores=summarise(frame,ds)
    draw(history,scores)
    latency(models,ds)
    print('Evaluated validation selection',selected,flush=True)


if __name__=='__main__':
    main()
