"""Paired interventions on the locked readouts plus matched AID CNN/ViT controls."""
import json
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from aid_prepare import DATA,ROOT,sha256file
from audit_analysis import paired
from audit_project import paired_views,path_rng
from consensus_trial import DEVICE,Images,split_pools
from evaluate_consensus import feather
from final_controls import OUT
from models import Classifier


def load(path,digest,expected,classes):
    if sha256file(path)!=expected: raise ValueError(f'Weight file changed: {path}')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['manifest']!=digest: raise ValueError('Checkpoint and image split differ')
    m=Classifier(ck['group'],num_classes=len(classes))
    m.load_state_dict(ck['state'])
    return m.eval().to(DEVICE)


def views(paths,x,ds,pools):
    yield 'clean',x
    for fill,k,view,geometry in paired_views(paths,x,ds,pools):
        if geometry: boxes=[b for b in geometry if b[1]==16]
        yield f'{fill}{k}',view
        if (fill,k)==('texture',16): yield 'feather16',feather(view,x,boxes)


@torch.inference_mode()
def run(dataset):
    folder=ROOT/'results'
    if dataset=='AID':folder/= 'aid_42'
    info=json.loads((folder/'manifest.json').read_bytes())
    digest=sha256file(folder/'manifest.json')
    proof=json.loads((folder/'consensus_42/checkpoints.json' if dataset=='EuroSAT' else folder/'checkpoints.json').read_bytes())
    ds=Images(DATA,info,'test');pools=split_pools(ds)
    model=load(folder/'consensus_42/consensus_validated.pt',digest,proof['consensus']['sha256'],info['classes'])
    last=model.layers[-1]
    disabled=deepcopy(last);disabled.consensus_mix.zero_()
    shared=deepcopy(last);shared.consensus_mix.fill_(last.consensus_mix.mean().item())
    cnn_controls={}
    if dataset=='AID':
        for group in 'BC':
            base=OUT/f'matched_{group}'
            cnn_controls['matched_'+group]=load(base/'distance_42/control.pt',digest,(base/'second.done').read_text(),info['classes'])
    captured=[]
    hook=last.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
    data=[]
    try:
        for x,y,paths in DataLoader(ds,batch_size=64):
            permutations=[torch.tensor(np.stack([path_rng(p,f'support-shuffle-{s}').permutation(64) for p in paths]),
                                       device=DEVICE,dtype=torch.long) for s in range(4)]
            for name,view in views(paths,x.to(DEVICE),ds,pools):
                logits=model(view)
                tokens=captured.pop()
                features=last.readouts(tokens)[0]
                preds={'consensus':logits,'selected_off':model.head(disabled.decode(features)),
                       'shared_mix':model.head(shared.decode(features))}
                for s,order in enumerate(permutations):
                    preds[f'shuffle{s}']=model.head(last.decode(last.readouts(tokens,order)[0]))
                for arm,m in cnn_controls.items():preds[arm]=m(view)
                for arm,output in preds.items():
                    data.extend(zip(paths,y.tolist(),[arm]*len(y),[name]*len(y),output.argmax(1).tolist()))
    finally:hook.remove()
    frame=pd.DataFrame(data,columns=['path','truth','arm','view','prediction'])
    reference=folder if dataset=='AID' else folder/'consensus_42'
    arch=pd.read_csv(reference/'test_predictions.csv.gz')
    index=['path','truth','view']
    def by_id(df,arm):return df[df.arm==arm].set_index(index).prediction.sort_index()
    if not by_id(frame,'consensus').equals(by_id(arch,'consensus')):
        raise ValueError('Full model and archived predictions disagree')
    if dataset=='EuroSAT' and not by_id(frame,'selected_off').equals(by_id(arch,'gate_off')):
        raise ValueError('Previously archived disabled gate differs')
    if not frame.groupby(['arm','view']).size().eq(len(ds)).all() or frame.duplicated(['path','arm','view']).any():
        raise ValueError('Unpaired predictions')
    frame.to_csv(OUT/f'{dataset}_control_predictions.csv.gz',index=False)
    contrasts=[('consensus','selected_off'),('consensus','shared_mix'),('consensus','shuffle0')]
    if dataset=='AID':
        frame=pd.concat([frame,arch[arch.arm.isin(['B','C','R','standard'])]],ignore_index=True)
        contrasts.extend([('matched_B','B'),('matched_C','C'),('matched_C','matched_B'),
                          ('consensus','matched_B'),('consensus','standard')])
    scores=[];effects=[]
    for v,part in frame.groupby('view'):
        wide=part.pivot(index=['path','truth'],columns='arm',values='prediction')
        y=wide.index.get_level_values('truth').to_numpy()
        for a,pr in wide.items():
            scores.append([dataset,a,v,len(y),int((pr==y).sum()),(pr==y).mean(),f1_score(y,pr,average='macro'),
                           int((pr!=wide.consensus).sum())])
        for l,r in contrasts:effects.append([dataset,l,r,v,*paired(wide[l]==y,wide[r]==y,y)])
    return scores,effects


def main():
    torch.set_num_threads(3);OUT.mkdir(exist_ok=True,parents=True)
    scores=[];effects=[]
    for dataset in ['EuroSAT','AID']:
        s,e=run(dataset);scores.extend(s);effects.extend(e)
    pd.DataFrame(scores,columns=['dataset','arm','view','n','hits','accuracy','macro_f1','changed_vs_full']).to_csv(OUT/'control_metrics.csv',index=False)
    pd.DataFrame(effects,columns=['dataset','left','right','view','corrected','regressed','delta_pp','lo95_pp','hi95_pp']).to_csv(OUT/'control_paired.csv',index=False)


if __name__=='__main__':main()
