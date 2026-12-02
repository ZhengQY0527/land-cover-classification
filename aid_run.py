"""Train the AID baselines and matched robust/readout stages on the locked split."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aid_prepare import CACHE, OUT, ROOT, sha256file
from geographic_train import fit_cached


def verify():
    info=json.loads((OUT/'manifest.json').read_bytes())
    audit=json.loads((OUT/'preparation.json').read_bytes())
    digest=sha256file(OUT/'manifest.json')
    if digest!=audit['manifest_sha256'] or sha256file(CACHE)!=info['cache_sha256']:
        raise ValueError('Manifest or resized cache differs from preparation')
    inv=pd.read_csv(OUT/'inventory.csv').set_index('id')
    usable=inv[inv.split.isin(info['splits'])]
    if usable.group.duplicated().any() or usable.pixel_sha256.duplicated().any():
        raise ValueError('Duplicate retained image')
    if inv.path.tolist()!=info['paths'] or len(inv)!=10000 or len(info['classes'])!=30:
        raise ValueError('Inventory or label mismatch')
    for name,indices in info['splits'].items():
        subset=inv[inv.split==name]
        if subset.index.tolist()!=indices or set(subset.category)!=set(info['classes']):
            raise ValueError(f'Split mismatch: {name}')
    pixels=np.load(CACHE,mmap_mode='r')
    if pixels.shape!=(len(inv),64,64,3) or pixels.dtype!=np.uint8 or info['cache_file']!=CACHE.name:
        raise ValueError('Unexpected input cache')
    counts=np.zeros((3,256),dtype=np.int64)
    train=np.array(info['splits']['train'])
    for batch in np.array_split(train,max(1,len(train)//128)):
        chunk=pixels[batch]
        for channel in range(3):
            counts[channel]+=np.bincount(chunk[:,:,:,channel].ravel(),minlength=256)
    levels=np.arange(256,dtype=np.float64)/255.
    mean=counts@levels/counts.sum(1)
    std=np.sqrt((counts*(levels[None,:]-mean[:,None])**2).sum(1)/counts.sum(1))
    if not (np.allclose(mean,info['mean'],rtol=0,atol=1e-9) and np.allclose(std,info['std'],rtol=0,atol=1e-9)):
        raise ValueError('Normalization differs from training-only pixel statistics')
    return info,digest


def backbones(info,digest):
    torch.set_num_threads(3)
    device=torch.device('cuda')
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    pixels=np.load(CACHE,mmap_mode='r')
    labels=np.array([info['classes'].index(Path(p).parent.name) for p in info['paths']],dtype=np.int64)
    def split(name):
        ids=info['splits'][name]
        return torch.from_numpy(pixels[ids]).to(device).permute(0,3,1,2),torch.tensor(labels[ids],device=device)
    train,y=split('train');val,vy=split('val')
    for group in ('A','B','C'):
        print(f'Training {group}',flush=True)
        torch.manual_seed(42)
        dest=OUT/f'{group}_42';dest.mkdir(exist_ok=True)
        config=dict(group=group,seed=42,epochs=100,batch=64,manifest=digest,precision=str(dtype),
                    optimizer='AdamW',lr=.0003,weight_decay=.05,num_classes=len(info['classes']))
        record=dest/'complete.json'
        if record.exists():
            if json.loads(record.read_bytes())['config']!=config or not (dest/'best.pt').is_file():
                raise ValueError('Unexpected completion record')
        else:
            fit_cached(group,info,train,y,val,vy,config,dest,device,dtype)


def main():
    info,digest=verify()
    backbones(info,digest)
    torch.cuda.empty_cache()
    stages=[
        ('initial_robust','finetune_robust.py',['--interpolate','--results',OUT],'patch_readout_42/Q_full_step.pt'),
        ('hierarchy_control','hierarchy_trial.py',['--control-only','--results',OUT],'hierarchy_42/control.pt'),
        ('distance_control','hierarchy_trial.py',['--control-only','--distance','--results',OUT],'distance_42/control.pt'),
        ('readout','consensus_trial.py',['--resume','--results',OUT],'consensus_42/consensus_validated.pt'),
        ('evaluation','aid_evaluate.py',[],'evaluation.json')]
    for name,script,flags,output in stages:
        mark=OUT/f'{name}.done'
        if mark.exists():
            if mark.read_text()!=digest or not (OUT/output).is_file(): raise ValueError(f'Invalid stage: {name}')
            continue
        print(f'Running {name}',flush=True)
        with (OUT/f'{name}_stage.log').open('a',encoding='utf8') as log:
            subprocess.run([sys.executable,'-u',str(ROOT/script),*map(str,flags)],cwd=ROOT,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        if not (OUT/output).is_file(): raise ValueError(f'Missing stage output: {output}')
        mark.write_text(digest)


if __name__=='__main__': main()
