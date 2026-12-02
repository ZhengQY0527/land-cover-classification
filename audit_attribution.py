"""Rank 16 nonoverlapping tiles on clean inputs, then test rankings using a different fill."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from audit_analysis import paired
from audit_project import FOCUS, OUT, RESULTS, ROOT, Images, load_models, path_rng


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    env=json.loads((OUT/'protocol.json').read_bytes())
    models=load_models(env['manifest'],device)
    ds=Images(ROOT/'data',json.loads((RESULTS/'manifest.json').read_bytes()),'test')
    lookup={p:i for i,p in enumerate(ds.paths)}
    donor=pd.read_csv(OUT/'geometry.csv.gz').query('patches==4').set_index('path').donor
    ids=[i for p,i in lookup.items() if Path(p).parent.name in FOCUS]
    tile_ids=torch.arange(16,device=device).reshape(4,4).repeat_interleave(16,0).repeat_interleave(16,1)
    rows=[]
    for x,y,paths in DataLoader(Subset(ds,ids),batch_size=48):
        x=x.to(device)
        texture=torch.stack([ds[lookup[donor[p]]][0] for p in paths]).to(device)
        random_tile=torch.tensor([path_rng(p,'attribution').integers(16) for p in paths],device=device)
        for name in ('A','R'):
            model=models[name]
            logits,rollout=model(x,explain=True)
            pred=logits.argmax(1,keepdim=True)
            clean_score=logits.gather(1,pred)
            coarse=rollout.reshape(-1,4,2,4,2).mean(dim=(2,4)).flatten(1)
            drops=[]
            for tile in range(16):
                probe=model(x.masked_fill(tile_ids==tile,0))
                drops.append(clean_score-probe.gather(1,pred))
            sensitivity=torch.cat(drops,1)
            choices={'rollout_high':coarse.argmax(1),'rollout_low':coarse.argmin(1),
                     'probe_high':sensitivity.argmax(1),'probe_low':sensitivity.argmin(1),'random':random_tile}
            for method,idx in choices.items():
                mask=tile_ids==idx[:,None,None]
                test=model(torch.where(mask[:,None],texture,x))
                score_drop=(clean_score-test.gather(1,pred)).flatten()
                rows.extend(zip(paths,y.tolist(),[name]*len(y),[method]*len(y),idx.tolist(),pred.flatten().tolist(),
                                test.argmax(1).tolist(),score_drop.tolist()))
    frame=pd.DataFrame(rows,columns=['path','truth','model','method','tile','clean','prediction','predicted_logit_drop'])
    frame.to_csv(OUT/'attribution_images.csv.gz',index=False)
    summary=[]; contrasts=[]
    for model,group in frame.groupby('model'):
        for method,one in group.groupby('method'):
            summary.append([model,method,len(one),(one.prediction==one.truth).mean(),one.predicted_logit_drop.mean()])
        wide=group.pivot(index=['path','truth'],columns='method',values='prediction')
        truth=wide.index.get_level_values('truth').to_numpy()
        for l,r in [('probe_high','probe_low'),('rollout_high','rollout_low'),('probe_high','rollout_high'),('probe_high','random')]:
            contrasts.append([model,l,r,*paired(wide[l]==truth,wide[r]==truth,truth)])
    pd.DataFrame(summary,columns=['model','method','n','accuracy','mean_predicted_logit_drop']).to_csv(OUT/'attribution.csv',index=False)
    pd.DataFrame(contrasts,columns=['model','first','second','corrected','regressed','delta_pp','lo95_pp','hi95_pp']).to_csv(OUT/'attribution_paired.csv',index=False)


if __name__=='__main__':
    main()
