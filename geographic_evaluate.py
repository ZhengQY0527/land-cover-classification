"""Paired held-region evaluation, with a bootstrap over entire test blocks."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix,f1_score

from audit_project import path_rng
from consensus_trial import CLASSES,DEVICE,Images,VIEWS,split_pools
from evaluate_consensus import collect
from geographic_split import OUT,ROOT
from models import Classifier


def paired_blocks(blocks,first,second):
    delta=np.asarray(first,int)-np.asarray(second,int)
    by_block=pd.DataFrame({'block':blocks,'delta':delta}).groupby('block').delta.agg(['sum','size'])
    rng=np.random.default_rng(42)
    sample=rng.integers(0,len(by_block),(10000,len(by_block)))
    dist=by_block['sum'].to_numpy()[sample].sum(1)/by_block['size'].to_numpy()[sample].sum(1)
    leave_one=(delta.sum()-by_block['sum'])/(len(delta)-by_block['size'])
    return [int((delta>0).sum()),int((delta<0).sum()),100*delta.mean(),*np.percentile(dist*100,[2.5,97.5]),
            int((by_block['sum']>0).sum()),int((by_block['sum']<0).sum()),100*leave_one.min(),100*leave_one.max()]


def summarize(frame,ds,locations):
    pools=split_pools(ds)
    donor={}
    for path in ds.paths:
        pool=pools[Path(path).parent.name]
        d=ds.paths[pool[path_rng(path,'donor').integers(len(pool))]]
        donor[path]=CLASSES.index(Path(d).parent.name)
    metrics=[];effects=[];sensitivity=[];conf=[];blocks=[]
    a,b=CLASSES.index('PermanentCrop'),CLASSES.index('HerbaceousVegetation')
    for view,part in frame.groupby('view'):
        wide=part.pivot(index='path',columns='arm',values='prediction')
        meta=locations.loc[wide.index]
        y=meta.label.map(CLASSES.index)
        for arm,pred in wide.items():
            cm=confusion_matrix(y,pred,labels=range(10))
            target=sum(pred==wide.index.map(donor)) if view.startswith(('feather','texture')) else None
            metrics.append([arm,view,len(y),int((pred==y).sum()),(pred==y).mean(),f1_score(y,pred,average='macro'),
                            target,cm[a,b],cm[b,a]])
            grouped=(pred==y).groupby(meta.block).agg(['size','sum'])
            blocks.extend((arm,view,block,int(row['size']),int(row['sum'])) for block,row in grouped.iterrows())
            conf.extend((arm,view,CLASSES[i],CLASSES[j],cm[i,j]) for i,j in np.ndindex(cm.shape))
        effects.append([view,*paired_blocks(meta.block,wide.standard==y,wide.R==y)])
        sensitivity.append([view,*paired_blocks(meta.block,wide.fixed58==y,wide.R==y)])
    pd.DataFrame(metrics,columns=['arm','view','n','hits','accuracy','macro_f1','donor_hits','crop_to_herb','herb_to_crop']).to_csv(OUT/'metrics.csv',index=False)
    fields=['view','corrected','regressed','delta_pp','block_lo95','block_hi95','blocks_up','blocks_down','leave_one_min_pp','leave_one_max_pp']
    pd.DataFrame(effects,columns=fields).to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(sensitivity,columns=fields).to_csv(OUT/'paired_fixed58.csv',index=False)
    pd.DataFrame(blocks,columns=['arm','view','block','n','hits']).to_csv(OUT/'per_block.csv',index=False)
    pd.DataFrame(conf,columns=['arm','view','truth','prediction','n']).to_csv(OUT/'confusion.csv',index=False)


def figure(locations):
    df=pd.read_csv(OUT/'metrics.csv').set_index(['arm','view'])
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for split,color in [('train','#9ca7aa'),('val','#d49132'),('test','#167fa4'),('buffer','#ba4d67')]:
        sub=locations[locations.split==split]
        axes[0].scatter(sub.longitude,sub.latitude,s=3,alpha=.65,color=color,label=f'{split} ({len(sub):,})',rasterized=True)
    axes[0].set(xlabel='Longitude',ylabel='Latitude',title='Geographic holdout')
    axes[0].legend(fontsize=8)
    for arm,color,label in [('R','#637484','Robust baseline R'),('fixed58','#107c73','Fixed epoch 58'),
                            ('standard','#aa6253','Validation selection')]:
        if arm=='standard' and df.loc['standard','hits'].equals(df.loc['R','hits']): continue
        values=[100*df.loc[(arm,k),'accuracy'] for k in ('clean','texture4','texture8','texture16')]
        axes[1].plot([0,6.25,12.5,25],values,'o-',color=color,label=label)
    axes[1].set(xlabel='Other-class texture area (%)',ylabel='Test accuracy (%)',xticks=[0,6.25,12.5,25],title='Previously unseen spatial blocks')
    axes[1].grid(axis='y',alpha=.25);axes[1].legend()
    fig.savefig(OUT/'geography_and_accuracy.png',dpi=180);plt.close(fig)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    raw=(OUT/'manifest.json').read_bytes();digest=hashlib.sha256(raw).hexdigest()
    info=json.loads(raw)
    selection=json.loads((OUT/'consensus_42/deployment_selection.json').read_bytes())
    weights={'R':OUT/'distance_42/control.pt','standard':OUT/'consensus_42/standard_validated.pt',
             'fixed58':OUT/'consensus_42/standard_locked58.pt'}
    models={};proof={}
    for arm,path in weights.items():
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck['manifest']!=digest: raise ValueError('Checkpoint and geographic split differ')
        m=Classifier(ck.get('group','C'));m.load_state_dict(ck['state'])
        models[arm]=m.to(DEVICE).eval()
        proof[arm]=dict(epoch=ck['epoch'],fraction=ck.get('fraction',1),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if arm=='standard': expected=ck['validation']
    val=collect(models,Images(ROOT/'data',info,'val'),'val',OUT)
    for view in VIEWS:
        sub=val[(val.arm=='standard')&(val.view==view)]
        if int((sub.truth==sub.prediction).sum())!=expected[view]:
            raise ValueError(f'Full validation inference differs from selection: {view}')
    ds=Images(ROOT/'data',info,'test')
    frame=collect(models,ds,'test',OUT)
    locations=pd.read_csv(OUT/'locations.csv').set_index('path')
    if set(ds.paths)!=set(locations[locations.split=='test'].index): raise ValueError('Test ID mismatch')
    summarize(frame,ds,locations)
    figure(locations)
    (OUT/'evaluation.json').write_text(json.dumps(dict(selection=selection,weights=proof,manifest=digest,
        bootstrap='10,000 paired resamples of complete geographic test blocks',image_predictions=len(frame)),indent=2),encoding='utf8')
    print('Geographic test complete',flush=True)


if __name__=='__main__': main()
