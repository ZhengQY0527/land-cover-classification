"""Verify primary experiment tables against image predictions; build the cross-study tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from aid_prepare import ROOT,sha256file
from audit_analysis import paired
from final_controls import OUT
from models import Classifier

RES=ROOT/'results'
CORPORA={'EuroSAT':RES,'EuroSAT-geo':RES/'geographic_42','AID':RES/'aid_42'}
GROUPS={'standard':'cls_only','fixed58':'cls_only','consensus':'consensus','R':'C','Dist':'distance',
        'gate_off':'consensus','prior75':'consensus','prior_gate_off':'consensus'}
HISTORICAL={'D':'D_42','E':'E_42','F':'compact/F_42','G':'lightweight/G_42','I':'serial/I_42'}
FOCUS={'EuroSAT':['Industrial','Residential','HerbaceousVegetation','PermanentCrop'],
       'AID':['Industrial','Commercial','DenseResidential','MediumResidential','SparseResidential']}


def readj(path):return json.loads(path.read_bytes())


def paths_by_split(info):
    return {s:[info['paths'][i] for i in ids] if 'cache_file' in info else ids for s,ids in info['splits'].items()}


def audit_table(folder,file,paths,classes):
    frame=pd.read_csv(folder/file)
    metrics=pd.read_csv(folder/'metrics.csv')
    if 'fill' in frame:
        for df in (frame,metrics):
            df.rename(columns={'model':'arm'},inplace=True)
            df['view']=np.where(df['fill']=='clean','clean',df['fill']+df.patches.astype(str))
    label=frame.path.map({p:classes.index(Path(p).parent.name) for p in paths})
    if label.isna().any() or not np.array_equal(label,frame.truth): raise ValueError(f'Truth differs: {folder}')
    if frame.duplicated(['path','arm','view']).any(): raise ValueError('Duplicate predictions')
    metrics=metrics.set_index(['arm','view']).sort_index()
    groups=frame.groupby(['arm','view'])
    if set(groups.groups)!=set(metrics.index):raise ValueError('Condition sets differ')
    for key,sub in groups:
        row=metrics.loc[key]
        hits=int((sub.truth==sub.prediction).sum())
        if len(sub)!=len(paths) or len(sub)!=row.n or hits!=row.hits or not np.isclose(hits/len(sub),row.accuracy):
            raise ValueError(f'Test coverage or hit count: {folder}, {key}')
        f1=f1_score(sub.truth,sub.prediction,labels=range(len(classes)),average='macro')
        if not np.isclose(f1,row.macro_f1):raise ValueError(f'Macro F1: {key}')
    return frame[['path','truth','arm','view','prediction']],metrics.reset_index()


def historical_catalog(result):
    history=[]
    def add(arm,role,architecture,accuracy,macro_f1,parameters,source):
        history.append(dict(arm=arm,role=role,architecture=architecture,accuracy=accuracy,
                            macro_f1=macro_f1,parameters=parameters,source=source))
    def count(group):return sum(p.numel() for p in Classifier(group).parameters())
    terms={'A':'patch ViT','B':'LSEVGG + GAP','C':'aligned convolution and patch embeddings',
           'D':'no 2D position embedding','E':'broadcast average local grid','F':'2 transformer layers',
           'G':'CNN with 192-channel last stage','I':'serial convolution tokenizer','R':'C + robust fine-tuning',
           'standard':'R + last-block CLS adaptation','consensus':'R + support-weighted CLS attention',
           'Dist':'distance bias from random initialization'}
    for a,note in terms.items():
        row=result[(result.dataset=='EuroSAT')&(result.arm==a)&(result['view']=='clean')].iloc[0]
        file=HISTORICAL[a]+'/predictions.csv' if a in HISTORICAL else (
            'consensus_42/metrics.csv' if a in ('standard','consensus') else 'project_audit_42/metrics.csv')
        add(a,'primary' if a in ['A','B','C','R','standard','consensus'] else 'structural control',
            note,row.accuracy,row.macro_f1,int(row.parameters),file)
    add('H','incomplete pilot','narrow CNN and 2-layer ViT',None,None,count('H'),'narrow/H_42/validation.csv')
    for a,folder in [('J','spatial_resumed'),('K','readout_42'),('L','calibrated_readout_42')]:
        file=f'{folder}/comparison.csv';t=pd.read_csv(RES/file)
        row=t[(t.group==a)&(t.split=='test')&(t['mode']=='single')].iloc[0]
        note={'J':'depthwise convolution in transformer FFN; optimizer restarted','K':'local classifier','L':'confidence-gated local classifier'}[a]
        add(a,'exploratory',note,row.accuracy,row.macro_f1,count(a),file)
    for source,entries in [
        ('patch_readout_42/test.csv',[('M','M','mean patch readout'),('N','N','attention patch readout')]),
        ('patch_readout_42/repair.csv',[('O','L','patch repair + L'),('P','L','patch repair + L')]),
        ('patch_readout_42/Q_test.csv',[(k,'C','robust teacher fine-tuning / validation blends') for k in ['Q','Q-blend','Q-full-step']]),
        ('hierarchy_42/hierarchy_test.csv',[('pyramid','pyramid','pool after layer 2'),('regional','regional','regional memory')]),
        ('distance_42/distance_test.csv',[('distance','distance','distance bias after robust warm start')])]:
        t=pd.read_csv(RES/source)
        if 'split' in t:t=t[t.split=='test']
        for a,group,note in entries:
            row=t[(t.group==a)&(t.condition=='clean')].iloc[0]
            add(a,'exploratory',note,row.accuracy,row.macro_f1,count(group),source)
    from fusion_trial import Gate
    t=pd.read_csv(RES/'fusion_42/test.csv').set_index('model')
    for a in ['equal','gate']:
        row=t.loc[a]
        n=sum(count(g) for g in 'BCJ')+(sum(p.numel() for p in Gate().parameters()) if a=='gate' else 0)
        add(a,'three-model ensemble','B + C + J',row.correct/4050,row.macro_f1,n,'fusion_42/test.csv')
    pd.DataFrame(history).to_csv(OUT/'eurosat_model_inventory.csv',index=False)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    tables=[];classes_rows=[];spatial=[];attention=[];checks={}
    for dataset,folder in CORPORA.items():
        info=readj(folder/'manifest.json');labels=info['classes'];splits=paths_by_split(info)
        count=sum(map(len,splits.values()))
        if len(set(p for ids in splits.values() for p in ids))!=count:raise ValueError('Split overlap')
        proof={}
        if dataset=='EuroSAT':
            main_proof=readj(folder/'project_audit_42/protocol.json')
            for arm,ck in main_proof['checkpoints'].items():proof[arm]=(folder/ck['path'],ck['sha256'])
            rproof=readj(folder/'consensus_42/checkpoints.json')
            for a in ['standard','consensus']:proof[a]=(folder/f'consensus_42/{a}_validated.pt',rproof[a]['sha256'])
            manifest=main_proof['manifest']
            sources=[(folder/'project_audit_42','predictions.csv.gz'),(folder/'consensus_42','test_predictions.csv.gz')]
        else:
            e=readj(folder/'evaluation.json');manifest=e['manifest']
            for a,ck in e['weights'].items():
                relative=ck.get('path') or {'R':'distance_42/control.pt','standard':'consensus_42/standard_validated.pt','fixed58':'consensus_42/standard_locked58.pt'}[a]
                proof[a]=(folder/relative,ck['sha256'])
            sources=[(folder,'test_predictions.csv.gz')]
        if sha256file(folder/'manifest.json')!=manifest:raise ValueError(f'Manifest changed: {dataset}')
        for f,h in proof.values():
            if sha256file(f)!=h:raise ValueError(f'Checkpoint changed: {f}')
        sections=[];nf=0
        for source,file in sources:
            pred,metrics=audit_table(source,file,splits['test'],labels);nf+=len(pred)
            sections.append(pred)
            keep=['arm','view','n','hits','accuracy','macro_f1']
            tables.append(metrics[keep].assign(dataset=dataset))
        frame=pd.concat(sections,ignore_index=True).drop_duplicates()
        if frame.duplicated(['arm','view','path']).any():raise ValueError('Overlapping evaluations disagree')
        checks[dataset]=dict(manifest=manifest,splits={s:len(v) for s,v in splits.items()},
            prediction_rows_verified=nf,checkpoint_hashes={k:v[1] for k,v in proof.items()})
        if dataset=='EuroSAT-geo':
            loc=pd.read_csv(folder/'locations.csv')
            blocks=[set(loc[loc.split==s].block) for s in ('train','val','test')]
            if any(blocks[i]&blocks[j] for i,j in [(0,1),(0,2),(1,2)]):raise ValueError('Geographic block leakage')
            continue
        for (a,v,i),sub in frame[frame['view'].isin(['clean','texture16'])].groupby(['arm','view','truth']):
            c=labels[i];hits=(sub.prediction==i).sum()
            classes_rows.append([dataset,a,v,c,len(sub),hits,hits/len(sub)])
        attfolder=folder if dataset=='AID' else folder/'consensus_42'
        att=pd.read_csv(attfolder/'attention_images.csv.gz')
        for arm,sub in att.groupby('arm'):
            wide=sub.pivot(index=['path','truth'],columns='mask',values='prediction')
            y=wide.index.get_level_values('truth').to_numpy()
            expected={p for p in splits['test'] if Path(p).parent.name in FOCUS[dataset]}
            if set(wide.index.get_level_values('path'))!=expected or wide.isna().any().any():raise ValueError('Attention subset mismatch')
            for other in ['low','random']:
                high=wide.high==y;ref=wide[other]==y
                attention.append([dataset,arm,other,len(y),high.mean(),ref.mean(),*paired(high,ref,y)])
        if dataset=='EuroSAT':
            base=frame[(frame['view']=='clean')].pivot(index=['path','truth'],columns='arm',values='prediction')
            for a,dest in HISTORICAL.items():
                hist=pd.read_csv(folder/dest/'predictions.csv')
                hist['truth']=hist.truth.map(labels.index);hist['prediction']=hist.prediction.map(labels.index)
                base[a]=hist.set_index(['path','truth']).prediction
                ck=readj(folder/dest/'metrics.json');history=pd.read_csv(folder/dest/'history.csv')
                if ck['manifest']!=manifest or history.epoch.tolist()!=list(range(1,101)) or base[a].isna().any():raise ValueError(a)
                y=base.index.get_level_values('truth').to_numpy()
                hits=int((base[a]==y).sum())
                if not np.isclose(ck['accuracy'],hits/len(y)):raise ValueError(f'Historical hits: {a}')
                tables.append(pd.DataFrame([dict(dataset=dataset,arm=a,view='clean',n=len(y),hits=hits,accuracy=ck['accuracy'],macro_f1=ck['macro_f1'])]))
            y=base.index.get_level_values('truth').to_numpy()
            for a in ['A','B','D','E','F','Dist']:
                spatial.append(['C',a,len(y),*paired(base.C==y,base[a]==y,y)])
    result=pd.concat(tables,ignore_index=True).drop_duplicates(['dataset','arm','view'])
    new=pd.read_csv(OUT/'control_metrics.csv')
    add=new[new.arm.isin(['matched_B','matched_C','selected_off','shared_mix','shuffle0','shuffle1','shuffle2','shuffle3'])]
    result=pd.concat([result,add[result.columns]],ignore_index=True)
    dims={}
    for ds,a in result[['dataset','arm']].drop_duplicates().itertuples(index=False,name=None):
        group=GROUPS.get(a,a)
        if a.startswith('matched_'):group=a[-1]
        if a.startswith('shuffle') or a in ['selected_off','shared_mix']:group='consensus'
        dims[ds,a]=sum(p.numel() for p in Classifier(group,num_classes=30 if ds=='AID' else 10).parameters())
    result['parameters']=[dims[ds,a] for ds,a in zip(result.dataset,result.arm)]
    result.sort_values(['dataset','arm','view']).to_csv(OUT/'model_results.csv',index=False)
    historical_catalog(result)
    pd.DataFrame(classes_rows,columns=['dataset','arm','view','class','n','hits','recall']).to_csv(OUT/'class_results.csv',index=False)
    cols=['corrected','regressed','delta_pp','lo95_pp','hi95_pp']
    pd.DataFrame(spatial,columns=['left','right','n',*cols]).to_csv(OUT/'spatial_paired.csv',index=False)
    pd.DataFrame(attention,columns=['dataset','arm','reference_mask','n','high_accuracy','reference_accuracy',*cols]).to_csv(OUT/'attention_paired.csv',index=False)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
    print('Verified',sum(c['prediction_rows_verified'] for c in checks.values()),'archived predictions')


if __name__=='__main__':main()
