"""Evaluate the locked AID models on identical images, donor patches and mask locations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support

from aid_prepare import DATA,OUT,sha256file
from audit_analysis import paired
from audit_project import path_rng
from consensus_trial import DEVICE,Images,VIEWS,split_pools
from evaluate_consensus import collect
from models import Classifier


WEIGHTS={'A':'A_42/best.pt','B':'B_42/best.pt','C':'C_42/best.pt','R':'distance_42/control.pt',
         'standard':'consensus_42/standard_validated.pt','consensus':'consensus_42/consensus_validated.pt',
         'fixed58':'consensus_42/standard_locked58.pt','prior75':'consensus_42/consensus_prior.pt',
         'prior_gate_off':'consensus_42/consensus_prior.pt'}
NAMES={'A':'ViT','B':'LSEVGG','C':'Grid ViT','R':'Robust grid','standard':'CLS readout','consensus':'Consensus',
       'fixed58':'Fixed epoch 58','prior75':'Fixed blend 0.75','prior_gate_off':'Fixed blend, gate disabled'}


def summarize(frame,ds,proof):
    classes=ds.info['classes']; idx=list(range(len(classes)))
    pools=split_pools(ds)
    donors={}
    for path in ds.paths:
        pool=pools[Path(path).parent.name]
        donor=ds.paths[pool[path_rng(path,'donor').integers(len(pool))]]
        donors[path]=classes.index(Path(donor).parent.name)
    metrics=[]; per_class=[]; confusion=[];effects=[]
    contrasts=[('C','A'),('C','B'),('B','A'),('R','C'),('R','B'),('standard','B'),('standard','R'),('consensus','R'),
               ('consensus','standard'),('fixed58','R'),('prior75','R'),('prior75','prior_gate_off')]
    for view,part in frame.groupby('view'):
        wide=part.pivot(index=['path','truth'],columns='arm',values='prediction')
        truth=wide.index.get_level_values('truth').to_numpy()
        donor=wide.index.get_level_values('path').map(donors).to_numpy()
        if set(wide.index.get_level_values('path'))!=set(ds.paths) or wide.isna().any().any():
            raise ValueError(f'Unpaired or missing samples in {view}')
        for arm,pr in wide.items():
            pred=pr.to_numpy()
            cm=confusion_matrix(truth,pred,labels=idx)
            precision,recall,f1,n=precision_recall_fscore_support(truth,pred,labels=idx,zero_division=0)
            swap=[]
            for family in ds.info['focus_families']:
                family_ids=[classes.index(c) for c in family]
                sub=cm[np.ix_(family_ids,family_ids)]
                swap.append(int(sub.sum()-sub.trace()))
            hits=int((truth==pred).sum())
            metrics.append(dict(arm=arm,view=view,parameters=proof[arm]['parameters'],n=len(truth),hits=hits,
                                accuracy=hits/len(truth),macro_f1=f1.mean(),balanced_acc=recall.mean(),
                                donor_hits=int((pred==donor).sum()) if view.startswith(('texture','feather')) else None,
                                housing_swaps=swap[0],industrial_commercial_swaps=swap[1]))
            per_class.extend((arm,view,c,int(n[i]),int(cm[i,i]),precision[i],recall[i],f1[i]) for i,c in enumerate(classes))
            confusion.extend((arm,view,classes[i],classes[j],int(cm[i,j]),cm[i,j]/n[i]) for i,j in np.ndindex(cm.shape))
        for left,right in contrasts:
            effects.append((left,right,view,*paired(wide[left]==truth,wide[right]==truth,truth)))
    scores=pd.DataFrame(metrics)
    scores.to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(per_class,columns=['arm','view','class','n','hits','precision','recall','f1']).to_csv(OUT/'per_class.csv',index=False)
    pd.DataFrame(confusion,columns=['arm','view','truth','prediction','count','row_fraction']).to_csv(OUT/'confusion.csv.gz',index=False)
    pd.DataFrame(effects,columns=['left','right','view','corrected','regressed','delta_pp','lo95_pp','hi95_pp']).to_csv(OUT/'paired.csv',index=False)
    return scores


def graphs(frame,scores,classes):
    fig,ax=plt.subplots(figsize=(7,3.6),layout='constrained')
    for arm in ('A','B','C'):
        history=pd.read_csv(OUT/f'{arm}_42/history.csv')
        ax.plot(history.epoch,100*history.val_f1,label=NAMES[arm],lw=1.7)
        best=history.loc[history.val_f1.idxmax()]
        ax.scatter(best.epoch,100*best.val_f1,s=22,color=ax.lines[-1].get_color())
    ax.set(xlabel='Training epoch',ylabel='Validation macro F1 (%)',title='Model selection on AID validation images')
    ax.grid(axis='y',alpha=.25);ax.legend()
    fig.savefig(OUT/'learning_curves.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for ax,fill,title in zip(axes,['texture','noise'],['Other-class texture','Gaussian noise']):
        for arm in ('A','B','C','R','standard','consensus'):
            s=scores[scores.arm==arm].set_index('view')
            vals=100*s.loc[['clean',fill+'4',fill+'8',fill+'16'],'accuracy'].values
            ax.plot([0,6.25,12.5,25],vals,marker='o',markersize=4,ls='--' if arm in ('standard','consensus') else '-',label=NAMES[arm])
        ax.set(xlabel='Occluded area (%)',xticks=[0,6.25,12.5,25],title=title)
        ax.grid(axis='y',alpha=.25)
    axes[0].set_ylabel('Test accuracy (%)')
    axes[0].legend(fontsize=7,ncol=2)
    fig.savefig(OUT/'robustness.png',dpi=180);plt.close(fig)
    for arm in WEIGHTS:
        part=frame[(frame.arm==arm)&(frame.view=='clean')]
        cm=confusion_matrix(part.truth,part.prediction,labels=range(len(classes)))
        fig,ax=plt.subplots(figsize=(9,8),layout='constrained')
        im=ax.imshow(cm/cm.sum(1,keepdims=True),vmin=0,vmax=1,cmap='Blues')
        for i,j in zip(*np.nonzero(cm)):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=5.6,color='white' if cm[i,j]/cm[i].sum()>.55 else '#1f3344')
        ax.set(xticks=range(30),yticks=range(30),xticklabels=classes,yticklabels=classes,
               xlabel='Predicted class',ylabel='True class',title=f'AID · {NAMES[arm]} · clean test images')
        ax.tick_params(axis='x',rotation=90,labelsize=7);ax.tick_params(axis='y',labelsize=7)
        fig.colorbar(im,ax=ax,shrink=.7,label='Fraction of true class')
        fig.savefig(OUT/f'confusion_{arm}.png',dpi=165);plt.close(fig)


def error_gallery(frame,ds,model,arm):
    clean=frame[(frame.arm==arm)&(frame.view=='clean')]
    classes=ds.info['classes'];lookup={p:i for i,p in enumerate(ds.paths)}
    errors=clean[clean.truth!=clean.prediction]
    top=errors.groupby(['truth','prediction']).size().sort_values(ascending=False).head(3)
    fig,axes=plt.subplots(len(top),3,figsize=(8,2.35*len(top)),squeeze=False,layout='constrained')
    cases=[]
    for row,((a,b),n) in enumerate(top.items()):
        p=errors[(errors.truth==a)&(errors.prediction==b)].path.sort_values().iloc[0]
        image=ds.pixels[ds.indices[lookup[p]]]
        x=ds[lookup[p]][0][None].to(DEVICE)
        _,weights=model(x,explain=True)
        weights=weights[0].reshape(8,8).cpu().numpy()
        with Image.open(DATA/p) as im: axes[row,0].imshow(im)
        axes[row,1].imshow(image,interpolation='nearest')
        axes[row,2].imshow(image)
        axes[row,2].imshow(weights,alpha=.52,cmap='inferno',extent=(-.5,63.5,63.5,-.5),interpolation='bilinear')
        axes[row,0].set_ylabel(f'{classes[a]}\nto {classes[b]}',fontsize=9)
        for ax in axes[row]:
            ax.set_xticks([]);ax.set_yticks([])
        cases.append(dict(arm=arm,path=p,truth=classes[a],prediction=classes[b],direction_count=int(n)))
    for ax,label in zip(axes[0],['Original (600 px)','Model input (64 px)','Attention rollout']):
        ax.set_title(label,fontsize=9)
    fig.savefig(OUT/'error_examples.png',dpi=160);plt.close(fig)
    pd.DataFrame(cases).to_csv(OUT/'error_examples.csv',index=False)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    info=json.loads((OUT/'manifest.json').read_bytes());digest=sha256file(OUT/'manifest.json')
    selection=json.loads((OUT/'consensus_42/deployment_selection.json').read_bytes())
    models={};proof={};expected={}
    for arm,relative in WEIGHTS.items():
        path=OUT/relative
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck['manifest']!=digest: raise ValueError(f'Manifest mismatch: {arm}')
        m=Classifier(ck.get('group','C'),num_classes=len(info['classes']))
        m.load_state_dict(ck['state'])
        if arm=='prior_gate_off': m.layers[-1].consensus_mix.zero_()
        models[arm]=m.to(DEVICE).eval()
        proof[arm]=dict(path=relative,sha256=sha256file(path),epoch=ck['epoch'],fraction=ck.get('fraction',1.),
                        parameters=sum(p.numel() for p in m.parameters()))
        if arm in ('consensus','prior75','prior_gate_off'):
            proof[arm]['consensus_mix']=m.layers[-1].consensus_mix.detach().cpu().tolist()
        if arm in ('standard','consensus'): expected[arm]=ck['validation']
    (OUT/'checkpoints.json').write_text(json.dumps(proof,indent=2),encoding='utf8')
    val=collect({k:models[k] for k in expected},Images(DATA,info,'val'),'val',OUT)
    for arm,row in expected.items():
        for view in VIEWS:
            sub=val[(val.arm==arm)&(val.view==view)]
            if (sub.truth==sub.prediction).sum()!=row[view]: raise ValueError(f'Validation prediction mismatch: {arm}/{view}')
    ds=Images(DATA,info,'test')
    frame=collect(models,ds,'test',OUT)
    scores=summarize(frame,ds,proof)
    graphs(frame,scores,info['classes'])
    arm=selection['selected']
    error_gallery(frame,ds,models[arm],arm)
    (OUT/'evaluation.json').write_text(json.dumps(dict(selection=selection,manifest=digest,weights=proof,
        image_predictions=len(frame),test_images=len(ds),paired_bootstrap='5000 within-class image resamples; seed 42'),indent=2),encoding='utf8')
    print(scores[scores.view.isin(['clean','texture16'])].to_string(index=False),flush=True)


if __name__=='__main__': main()
