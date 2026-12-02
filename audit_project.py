"""Repeatable seed-42 EuroSAT audit. Run from any directory with trained checkpoints."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data import CLASSES, Images, read_image
from deployment import inference_copy
from models import Classifier

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
OUT = RESULTS / 'project_audit_42'
CHECKPOINTS = {
    'A': ('A', 'A_42/best.pt'), 'B': ('B', 'B_42/best.pt'),
    'C': ('C', 'C_42/best.pt'), 'R': ('C', 'distance_42/control.pt'),
    'Dist': ('distance', 'distance_full_100/distance_42/best.pt'),
}
FOCUS = {'Industrial', 'Residential', 'PermanentCrop', 'HerbaceousVegetation'}


def path_rng(path, stream):
    key = f'42/{stream}/{path}'.encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))


def verify_data(info):
    seen_paths, hashes, duplicates, counts = set(), {}, [], []
    for split, paths in info['splits'].items():
        by_class = dict.fromkeys(CLASSES, 0)
        for path in paths:
            if path in seen_paths:
                raise ValueError(f'Duplicate manifest path: {path}')
            seen_paths.add(path)
            by_class[Path(path).parent.name] += 1
            digest = hashlib.sha256(read_image(ROOT/'data'/path).tobytes()).hexdigest()
            hashes.setdefault(digest, []).append((split, path))
        counts.extend((split, category, n) for category, n in by_class.items())
    for digest, items in hashes.items():
        if len(items) > 1:
            cross = len({split for split, _ in items}) > 1
            duplicates.extend((digest, split, path, cross) for split, path in items)
    folders={Path(p).parent.parent for p in seen_paths}
    on_disk = {p.relative_to(ROOT/'data').as_posix() for folder in folders for p in (ROOT/'data'/folder).rglob('*.jpg')}
    if seen_paths != on_disk:
        raise ValueError('Manifest differs from the set of JPEG paths on disk')
    pd.DataFrame(counts, columns=['split','category','n']).to_csv(OUT/'split_counts.csv', index=False)
    pd.DataFrame(duplicates, columns=['rgb_hash','split','path','cross_split']).to_csv(OUT/'duplicates.csv', index=False)


def load_models(fingerprint, device):
    models = {}
    for name, (group, path) in CHECKPOINTS.items():
        checkpoint = torch.load(RESULTS/path, map_location='cpu', weights_only=True)
        if checkpoint['manifest'] != fingerprint:
            raise ValueError(f'{name} checkpoint and manifest differ')
        model = Classifier(group)
        model.load_state_dict(checkpoint['state'])
        models[name] = model.eval().to(device)
    return models


def paired_views(paths, x, ds, donor_pools):
    """Quantile-coupled unaligned rectangles are nested with uniform marginal origins."""
    rectangles, donor_images, gaussian, records = [], [], [], []
    for path in paths:
        rng = path_rng(path, 'geometry')
        row_q, col_q = rng.random(2)
        rotated = rng.integers(2)
        pool = donor_pools[Path(path).parent.name]
        donor = pool[path_rng(path, 'donor').integers(len(pool))]
        donor_images.append(ds[donor][0])
        gaussian.append(path_rng(path, 'noise').standard_normal((3,64,64),dtype=np.float32)*.6)
        boxes = []
        for patches, (h,w) in zip((4,8,16), ((16,16),(16,32),(32,32))):
            if rotated:
                h,w = w,h
            row,col = int(row_q*(65-h)),int(col_q*(65-w))
            boxes.append((row,col,h,w))
            records.append((path,patches,row,col,h,w,ds.paths[donor]))
        rectangles.append(boxes)
    texture = torch.stack(donor_images).to(x.device)
    noise = torch.from_numpy(np.stack(gaussian)).to(x.device)
    coords = torch.arange(64, device=x.device)
    for index,k in enumerate((4,8,16)):
        r,c,h,w = torch.tensor(rectangles,device=x.device)[:,index].T[:,:,None,None]
        region = ((coords[:,None]>=r)&(coords[:,None]<r+h)&(coords>=c)&(coords<c+w)).unsqueeze(1)
        for fill, values in [('mean',0.),('noise',noise),('texture',texture)]:
            yield fill,k,torch.where(region,values,x),records if index==0 and fill=='mean' else []


def evaluate(models, ds, batch, device):
    pools = {c: sorted((i for i,p in enumerate(ds.paths) if Path(p).parent.name!=c),
                       key=ds.paths.__getitem__) for c in CLASSES}
    rows, geometry, interventions = [], [], []
    for x,y,paths in DataLoader(ds,batch_size=batch):
        x = x.to(device)
        def record(condition, k, view):
            for name, model in models.items():
                prediction = model(view).argmax(1).tolist()
                rows.extend(zip(paths,y.tolist(),[name]*len(y),[condition]*len(y),[k]*len(y),prediction))
        record('clean',0,x)
        for fill,k,view,boxes in paired_views(paths,x,ds,pools):
            geometry.extend(boxes)
            record(fill,k,view)
        ids = [i for i,p in enumerate(paths) if Path(p).parent.name in FOCUS]
        if ids:
            selected = x[ids]
            labels = y[ids].to(device)
            random_ranks = torch.tensor(np.stack([path_rng(paths[i],'rank').random(64) for i in ids]),device=device)
            for name in ('A','C','R'):
                model = models[name]
                logits, attention = model(selected, explain=True)
                for order,rank in [('high',attention),('low',-attention),('random',random_ranks)]:
                    idx = rank.topk(8).indices
                    mask = torch.zeros_like(rank,dtype=torch.bool).scatter_(1,idx,True)
                    mask = mask.reshape(-1,1,8,8).repeat_interleave(8,2).repeat_interleave(8,3)
                    hidden = model(selected.masked_fill(mask,0))
                    drop = (logits-hidden).gather(1,labels[:,None]).flatten().tolist()
                    interventions.extend(zip([paths[i] for i in ids], labels.tolist(), [name]*len(ids),
                                             [order]*len(ids), logits.argmax(1).tolist(),hidden.argmax(1).tolist(),drop))
        print(f'paired predictions {len(rows)}', flush=True)
    pd.DataFrame(rows, columns=['path','truth','model','fill','patches','prediction']).to_csv(OUT/'predictions.csv.gz',index=False)
    pd.DataFrame(geometry,columns=['path','patches','row','col','height','width','donor']).to_csv(OUT/'geometry.csv.gz',index=False)
    pd.DataFrame(interventions,columns=['path','truth','model','rank','clean','masked','logit_drop']).to_csv(OUT/'interventions.csv.gz',index=False)


def deployment_trial(original, ds, batch, device, output, check_bounds):
    variants = {'full': original, 'cls': inference_copy(original,fold_bn=False),
                'fold': inference_copy(original,cls_only=False), 'both': inference_copy(original)}
    stats = {name:[0,0.,0.] for name in variants}
    for x,_,_ in DataLoader(ds,batch_size=batch):
        x=x.to(device)
        base=original(x)
        _, att=original(x,explain=True)
        for name,model in variants.items():
            if name=='full':
                continue
            logits=model(x)
            _, attention=model(x,explain=True)
            s=stats[name]
            s[0]+=int((base.argmax(1)!=logits.argmax(1)).sum())
            s[1]=max(s[1],float((base-logits).abs().max()))
            s[2]=max(s[2],float((att-attention).abs().max()))
    rows=[]
    rng=np.random.default_rng(42)
    def sync():
        if device=='cuda':
            torch.cuda.synchronize()
    for size in (1,32):
        sample=torch.stack([ds[i][0] for i in range(size)]).to(device)
        timings={n:[] for n in variants}
        for run in range(65):
            for name in rng.permutation(list(variants)):
                sync()
                start=time.perf_counter()
                variants[name](sample)
                sync()
                if run>=15:
                    timings[name].append((time.perf_counter()-start)*1000)
        for n,times in timings.items():
            rows.append([n,size,*stats[n],sum(p.numel() for p in variants[n].parameters()),
                         sum(isinstance(m,torch.nn.BatchNorm2d) for m in variants[n].modules()),
                         len(times),*np.percentile(times,[25,50,75,95])])
    pd.DataFrame(rows,columns=['variant','batch','changed','max_logits','max_rollout','parameters','bn_layers',
                              'reps','p25_ms','median_ms','p75_ms','p95_ms']).to_csv(OUT/output,index=False)
    if check_bounds and any(n or logits>1e-3 or att>1e-4 for n,logits,att in stats.values()):
        raise ValueError(f'Equivalence bounds exceeded: {stats}')


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--deployment-only', action='store_true')
    args=parser.parse_args()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(3)
    OUT.mkdir(parents=True,exist_ok=True)
    raw=(RESULTS/'manifest.json').read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    info=json.loads(raw)
    models=load_models(digest,device)
    ds=Images(ROOT/'data',info,'test')
    env=dict(manifest=digest,torch=str(torch.__version__),device=torch.cuda.get_device_name() if device=='cuda' else 'CPU',
             batch=args.batch,seed=42,cudnn_tf32_default=torch.backends.cudnn.allow_tf32,
             matmul_tf32_default=torch.backends.cuda.matmul.allow_tf32,
             checkpoints={k:dict(path=p,sha256=hashlib.sha256((RESULTS/p).read_bytes()).hexdigest())
                                                  for k,(_,p) in CHECKPOINTS.items()})
    (OUT/'protocol.json').write_text(json.dumps(env,indent=2),encoding='utf8')
    if not args.deployment_only:
        verify_data(info)
        evaluate(models,ds,args.batch,device)
    deployment_trial(models['R'],ds,args.batch,device,'deployment_native.csv',False)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    deployment_trial(models['R'],ds,args.batch,device,'deployment.csv',True)
    print('Audit inference complete.',flush=True)


if __name__=='__main__':
    main()
