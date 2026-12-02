"""Summarize the paired audit predictions and render publication figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score

from audit_project import CHECKPOINTS, CLASSES, OUT, RESULTS, ROOT, Images, load_models

NAMES = {'A':'ViT','B':'LSEVGG','C':'Fixed grid','R':'Robust fixed grid','Dist':'Distance bias'}
COLORS = dict(zip(NAMES,['#4167a4','#ac681a','#308271','#9a3766','#6c5bab']))
SHORT = ['Annual','Forest','Herb.','Highway','Indust.','Pasture','Perm.','Resid.','River','Sea/lake']


def paired(left, right, y):
    """Stratified image bootstrap via the multinomial law for {-1,0,+1}."""
    diff = np.asarray(left,dtype=int)-np.asarray(right,dtype=int)
    rng = np.random.default_rng(42)
    samples = np.zeros(5000)
    for label in np.unique(y):
        values=diff[np.asarray(y)==label]
        counts=np.bincount(values+1,minlength=3)
        draws=rng.multinomial(len(values),counts/len(values),size=len(samples))
        samples+=draws[:,2]-draws[:,0]
    lo,hi=np.percentile(samples*100/len(diff),[2.5,97.5])
    return [int((diff>0).sum()),int((diff<0).sum()),100*diff.mean(),lo,hi]


def summaries(df,att):
    scores, contrasts, classes = [], [], []
    for (fill,k),block in df.groupby(['fill','patches']):
        frame=block.pivot(index=['path','truth'],columns='model',values='prediction')
        y=frame.index.get_level_values('truth').to_numpy()
        if len(y)!=4050 or frame.isna().any().any() or set(frame)!=set(CHECKPOINTS):
            raise ValueError('Incomplete paired condition')
        for m,p in frame.items():
            correct=p.to_numpy()==y
            scores.append([m,fill,k,len(y),sum(correct),correct.mean(),f1_score(y,p,average='macro')])
            cm=confusion_matrix(y,p,labels=range(10))
            for i,c in enumerate(CLASSES):
                for j,pred in enumerate(CLASSES):
                    classes.append([m,fill,k,c,pred,cm[i,j],cm[i,j]/cm[i].sum()])
        for left,right in [('R','C'),('R','B'),('R','A'),('Dist','C'),('C','A')]:
            contrasts.append([left,right,fill,k,*paired(frame[left]==y,frame[right]==y,y)])
    cols=['corrected','regressed','delta_pp','lo95_pp','hi95_pp']
    pd.DataFrame(contrasts,columns=['left','right','fill','patches',*cols]).to_csv(OUT/'paired.csv',index=False)
    scores=pd.DataFrame(scores,columns=['model','fill','patches','n','hits','accuracy','macro_f1'])
    scores.to_csv(OUT/'metrics.csv',index=False)
    cm=pd.DataFrame(classes,columns=['model','fill','patches','truth','prediction','count','rate'])
    cm.to_csv(OUT/'confusion.csv',index=False)
    attention, rank_pairs=[],[]
    for m,group in att.groupby('model'):
        table=group.pivot(index=['path','truth'],columns='rank',values='masked')
        truth=table.index.get_level_values('truth').to_numpy()
        for a,b in [('high','low'),('high','random')]:
            rank_pairs.append([m,a,b,*paired(table[a]==truth,table[b]==truth,truth)])
        for rank,one in group.groupby('rank'):
            clean=one.clean==one.truth
            attention.append([m,rank,len(one),(one.masked==one.truth).mean(),
                              (one.loc[clean,'masked']!=one.loc[clean,'truth']).mean(),one.logit_drop.mean()])
    pd.DataFrame(attention,columns=['model','rank','n','accuracy','flip_given_clean_correct','mean_true_logit_drop']).to_csv(OUT/'attention.csv',index=False)
    pd.DataFrame(rank_pairs,columns=['model','first','second',*cols]).to_csv(OUT/'attention_paired.csv',index=False)
    return scores,cm


def plots(scores,conf):
    fig,axes=plt.subplots(1,3,figsize=(11.2,3.35),sharey=True,layout='constrained')
    for ax,fill,title in zip(axes,['mean','noise','texture'],['Training RGB mean','Gaussian noise','Other-class texture']):
        for m,label in NAMES.items():
            line=scores[(scores.model==m)&scores.fill.isin(['clean',fill])].sort_values('patches')
            ax.plot(line.patches*100/64,line.accuracy*100,marker='o',ms=3.5,lw=2 if m=='R' else 1.4,
                    color=COLORS[m],label=label,linestyle='--' if m=='Dist' else '-')
        lower=10*np.floor(scores.accuracy.min()*10)
        ax.set(title=title,xlabel='Area hidden (%)',xticks=[0,6.25,12.5,25],ylim=(lower,100))
        ax.grid(axis='y',alpha=.25)
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].legend(fontsize=7,loc='lower left')
    fig.savefig(OUT/'occlusion_curves.png',dpi=200)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.8),layout='constrained')
    subset=conf[(conf['fill']=='texture')&(conf.patches==16)]
    for ax,m in zip(axes,['C','R']):
        one=subset[subset.model==m]
        val=one.pivot(index='truth',columns='prediction',values='rate').loc[CLASSES,CLASSES].values*100
        im=ax.imshow(val,cmap='Blues',vmin=0,vmax=100)
        for i,j in np.ndindex(val.shape):
            if val[i,j]>=1 or i==j:
                ax.text(j,i,f'{val[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if val[i,j]>50 else '#153246')
        ax.set(xticks=range(10),yticks=range(10),yticklabels=SHORT,xlabel='Prediction',title=NAMES[m])
        ax.set_xticklabels(SHORT,rotation=55,ha='right')
    axes[0].set_ylabel('True class')
    fig.colorbar(im,ax=axes,shrink=.72,label='Within-class rate (%)')
    fig.savefig(OUT/'texture_confusion.png',dpi=200)
    plt.close(fig)


@torch.inference_mode()
def examples(df):
    geo=pd.read_csv(OUT/'geometry.csv.gz').query('patches==16').set_index('path')
    table=df[(df['fill']=='texture')&(df.patches==16)].pivot(index=['path','truth'],columns='model',values='prediction').reset_index()
    paths=[]
    for focus,keep in [([4,7],'rescued'),([2,6],'regressed'),([2,6],'both wrong')]:
        candidate=table[table.truth.isin(focus)]
        ok=candidate.R==candidate.truth
        base=candidate.C==candidate.truth
        mask=(~base & ok) if keep=='rescued' else ((base & ~ok) if keep=='regressed' else (~base & ~ok))
        paths.append((keep,candidate.loc[mask].sort_values('path').iloc[0]))
    info=json.loads((RESULTS/'manifest.json').read_bytes())
    ds=Images(ROOT/'data',info,'test')
    lookup={p:i for i,p in enumerate(ds.paths)}
    env=json.loads((OUT/'protocol.json').read_text())
    model=load_models(env['manifest'],'cpu')['R']
    fig,axes=plt.subplots(3,4,figsize=(8.4,6.5),layout='constrained')
    records=[]
    for n,(case,row) in enumerate(paths):
        x=ds[lookup[row.path]][0]; g=geo.loc[row.path]
        donor=ds[lookup[g.donor]][0]
        y0,x0,h,w=map(int,(g.row,g.col,g.height,g.width))
        masked=x.clone()
        masked[:,y0:y0+h,x0:x0+w]=donor[:,y0:y0+h,x0:x0+w]
        _,attention=model(x.unsqueeze(0),explain=True)
        _,after=model(masked.unsqueeze(0),explain=True)
        low=min(float(attention.min()),float(after.min()))
        high=max(float(attention.max()),float(after.max()))
        for col,(tensor,heat) in enumerate([(x,None),(x,attention),(masked,None),(masked,after)]):
            ax=axes[n,col]
            rgb=(tensor.permute(1,2,0).numpy()*info['std']+info['mean']).clip(0,1)
            ax.imshow(rgb,interpolation='nearest')
            if heat is not None:
                ax.imshow(heat.reshape(8,8),extent=(-.5,63.5,63.5,-.5),interpolation='nearest',cmap='magma',alpha=.52,vmin=low,vmax=high)
            if col>=2:
                ax.add_patch(plt.Rectangle((x0-.5,y0-.5),w,h,fill=False,edgecolor='#39edd2',lw=1))
            ax.set(xticks=[],yticks=[])
            if n==0:
                ax.set_title(['Original','R rollout','25% texture','R rollout after'][col],fontsize=10)
            if col==0:
                ax.set_ylabel(f'{case}\n{SHORT[row.truth]}',fontsize=9)
        records.append(dict(case=case,path=row.path,truth=CLASSES[row.truth],fixed=CLASSES[row.C],robust=CLASSES[row.R],donor=g.donor))
    fig.savefig(OUT/'paired_examples.png',dpi=200)
    plt.close(fig)
    pd.DataFrame(records).to_csv(OUT/'examples.csv',index=False)


def main():
    df=pd.read_csv(OUT/'predictions.csv.gz')
    att=pd.read_csv(OUT/'interventions.csv.gz')
    geometry=pd.read_csv(OUT/'geometry.csv.gz')
    for _,box in geometry.groupby('path',sort=False):
        r,c,h,w=box.sort_values('patches')[['row','col','height','width']].to_numpy().T
        if not (np.all(np.diff(r)<=0) and np.all(np.diff(c)<=0) and np.all(np.diff(r+h)>=0)
                and np.all(np.diff(c+w)>=0) and np.array_equal(h*w,[256,512,1024])):
            raise ValueError('Occlusion areas or nesting differ from the protocol')
    texture=df[df['fill']=='texture'].merge(geometry[['path','patches','donor']],on=['path','patches'],validate='many_to_one')
    texture['donor_label']=texture.donor.map(lambda p:CLASSES.index(Path(p).parent.name))
    if (texture.donor_label==texture.truth).any():
        raise ValueError('Expected other-class donors')
    wrong=texture[texture.prediction!=texture.truth].copy()
    wrong['matches_donor']=wrong.prediction==wrong.donor_label
    wrong.groupby(['model','patches']).matches_donor.agg(['size','sum','mean']).to_csv(OUT/'donor_errors.csv')
    scores,cm=summaries(df,att)
    plots(scores,cm)
    examples(df)


if __name__=='__main__':
    main()
