"""Create a seed-42 EuroSAT spatial block holdout from published patch coordinates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from data import CLASSES, read_image

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/geographic_42'
RADIUS_KM=6371.0088
SPLITS=['train','val','test']


def cells(lat,lon):
    # Lambert azimuthal equal-area on a sphere centered on Europe, in kilometers.
    phi,lam=np.radians(lat),np.radians(lon-10)
    center=np.radians(52.)
    scale=np.sqrt(2/(1+np.sin(center)*np.sin(phi)+np.cos(center)*np.cos(phi)*np.cos(lam)))
    east=RADIUS_KM*scale*np.cos(phi)*np.sin(lam)
    north=RADIUS_KM*scale*(np.cos(center)*np.sin(phi)-np.sin(center)*np.cos(phi)*np.cos(lam))
    return [f'{int(x)}_{int(y)}' for x,y in zip(np.floor(east/100),np.floor(north/100))]


def distances(a,b):
    coords=['latitude','longitude']
    tree=BallTree(np.radians(b[coords].to_numpy()),metric='haversine')
    return tree.query(np.radians(a[coords].to_numpy()),k=1)[0][:,0]*RADIUS_KM


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,default=ROOT/'data/EuroSAT_locations.csv')
    args=p.parse_args()
    index=pd.read_csv(args.index,usecols=['image_path','label','latitude','longitude'])
    index['path']=index.image_path.map(lambda v:'EuroSAT_RGB/'+Path(v).parent.name+'/'+Path(v).stem+'.jpg')
    if index.path.duplicated().any() or not (index.label==index.path.str.split('/').str[1]).all():
        raise ValueError('Ambiguous path or class in the coordinate index')
    if not (index.latitude.between(20,75)&index.longitude.between(-35,45)).all():
        raise ValueError('Invalid European coordinates')
    disk={p.relative_to(ROOT/'data').as_posix() for p in (ROOT/'data/EuroSAT_RGB').rglob('*.jpg')}
    extra=set(index.path)-disk
    missing=sorted(disk-set(index.path))
    if extra or len(disk)!=27000 or missing:
        raise ValueError(f'Index coverage: disk {len(disk)}, unmatched {len(missing)}, extra {len(extra)}')
    frame=index.sort_values('path').copy()
    frame['block']=cells(frame.latitude,frame.longitude)
    counts=pd.crosstab(frame.block,frame.label).reindex(columns=CLASSES)
    counts_array=counts.to_numpy()
    total=counts_array.sum(0)
    target=np.array([.70,.15,.15])
    rng=np.random.default_rng(42)
    best=np.inf; chosen=None
    for _ in range(5000):
        assignment=rng.choice(3,len(counts),p=target)
        fraction=np.stack([counts_array[assignment==i].sum(0)/total for i in range(3)])
        if np.any(fraction<.04):
            continue
        score=np.mean(((fraction-target[:,None])/target[:,None])**2)
        if score<best:
            best=score; chosen=assignment.copy()
    if chosen is None: raise ValueError('No block allocation retained support for all classes')
    mapping=dict(zip(counts.index,np.array(SPLITS)[chosen]))
    frame['split']=frame.block.map(mapping)
    for split,protected in [('val',['test']),('train',['test','val'])]:
        subset=frame[frame.split==split]
        near=distances(subset,frame[frame.split.isin(protected)])<5.
        frame.loc[subset.index[near],'split']='buffer'
    minimum={}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        minimum[f'{a}_{b}']=float(distances(frame[frame.split==a],frame[frame.split==b]).min())
    if min(minimum.values())<5 or any(frame[frame.split.isin(SPLITS)].groupby('block').split.nunique()!=1):
        raise ValueError('Spatial split overlaps')
    splits={s:frame.loc[frame.split==s,'path'].tolist() for s in SPLITS}
    sums=np.zeros(3); squares=np.zeros(3)
    for path in splits['train']:
        rgb=np.asarray(read_image(ROOT/'data'/path),dtype=np.float64)/255.
        sums+=rgb.mean((0,1)); squares+=(rgb**2).mean((0,1))
    mean=sums/len(splits['train'])
    info=dict(classes=CLASSES,splits=splits,mean=mean.tolist(),
              std=np.sqrt(squares/len(splits['train'])-mean**2).tolist())
    OUT.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(info,indent=2).encode()
    dest=OUT/'manifest.json'
    if dest.exists() and dest.read_bytes()!=raw:
        raise ValueError('A different geographic manifest already exists')
    dest.write_bytes(raw)
    frame[['path','label','latitude','longitude','block','split']].to_csv(OUT/'locations.csv',index=False)
    pd.DataFrame({'unmatched_rgb':missing}).to_csv(OUT/'unmatched.csv',index=False)
    pd.crosstab(frame.label,frame.split).to_csv(OUT/'split_counts.csv')
    record=dict(index_source='https://github.com/pappoja/eurosat/blob/main/data/csv_data/dataset_index.csv',
                index_sha256=hashlib.sha256(args.index.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(raw).hexdigest(),
                seed=42,block_km=100,edge_buffer_km=5,minimum_center_km=minimum,matched=len(frame),
                unmatched=len(missing),counts=frame.split.value_counts().to_dict(),
                blocks=frame[frame.split.isin(SPLITS)].groupby('split').block.nunique().to_dict())
    (OUT/'split.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    print(record,flush=True)


if __name__=='__main__':
    main()
