"""Audit the original AID archive, group duplicate scenes, and lock the RGB-64 split."""
import argparse
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path,PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image,ImageOps
from scipy.fft import dctn

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/aid_42'
DATA=ROOT/'data'
CACHE=DATA/'AID_64.npy'


def views(image):
    for base in (image,image[:,::-1]):
        for k in range(4):
            yield np.rot90(base,k)


def phash(image):
    gray=image.astype(np.float32) @ np.array([.299,.587,.114],dtype=np.float32)
    freq=dctn(gray,type=2,norm='ortho')[:8,:8].flatten()
    bits=freq>np.median(freq[1:]);bits[0]=False
    return int.from_bytes(np.packbits(bits).tobytes(),'little')


def duplicate_groups(thumbs,rows):
    parents=list(range(len(rows)))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    def merge(i,j):
        ri,rj=root(i),root(j)
        parents[max(ri,rj)]=min(ri,rj)
    exact={};signatures=[];bands=defaultdict(list);edges=[]
    def keys(h):
        for shift in (0,13,26,39,52):
            yield shift,(h>>shift)&8191
    for i,(image,row) in enumerate(zip(thumbs,rows)):
        dig=row['pixel_sha256']
        if dig in exact:
            merge(i,exact[dig]);edges.append((i,exact[dig],'exact',0,0.))
        exact.setdefault(dig,i)
        for orientation,v in enumerate(views(image)):
            h=phash(v)
            if orientation==0: original=h
            candidates={j for key in keys(h) for j in bands[key]}
            for j in candidates:
                if root(j)==root(i): continue
                ham=(h^signatures[j]).bit_count()
                if ham<=4:
                    mae=np.abs(v.astype(np.int16)-thumbs[j]).mean()
                    if mae<=6.:
                        merge(i,j);edges.append((i,j,'perceptual',ham,float(mae)))
        signatures.append(original)
        for key in keys(original): bands[key].append(i)
    return [root(i) for i in range(len(rows))],edges


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip',type=Path,default=ROOT.parent/'AID_dataset.zip')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(exist_ok=True)
    rows=[]; thumb=[];pixels=[]
    with ZipFile(args.zip) as archive:
        names=sorted(p.filename for p in archive.infolist() if not p.is_dir())
        if len(names)!=10000 or len(set(names))!=len(names): raise ValueError('Expected 10,000 unique AID members')
        for name in names:
            path=PurePosixPath(name)
            if len(path.parts)!=3 or path.parts[0]!='AID' or '..' in path.parts or '\\' in name or path.suffix.lower()!='.jpg':
                raise ValueError(f'Unexpected AID member {name}')
            raw=archive.read(name)  # ZIP CRC checked before returning.
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
            with Image.open(io.BytesIO(raw)) as im:
                mode=im.mode; size=im.size
                rgb=ImageOps.exif_transpose(im).convert('RGB')
                digest=hashlib.sha256(rgb.tobytes()).hexdigest()
                if rgb.size!=(600,600): raise ValueError(f'Unexpected source dimensions: {name}, {rgb.size}')
                pixels.append(np.asarray(rgb.resize((64,64),Image.Resampling.LANCZOS)))
                thumb.append(np.asarray(rgb.resize((32,32),Image.Resampling.LANCZOS)))
            dest=DATA/path
            dest.parent.mkdir(exist_ok=True,parents=True)
            if dest.exists():
                if dest.read_bytes()!=raw: raise ValueError(f'Extracted original differs: {name}')
            else: dest.write_bytes(raw)
            rows.append(dict(path=name,category=path.parent.name,mode=mode,width=size[0],height=size[1],pixel_sha256=digest))
    print('Decoded and CRC-checked all original images.',flush=True)
    pixels=np.stack(pixels); groups,edges=duplicate_groups(thumb,rows)
    df=pd.DataFrame(rows);df['group']=groups;df['split']='duplicate'
    classes=sorted(df.category.unique())
    if len(classes)!=30: raise ValueError('Expected 30 classes')
    reps=[]
    for _,block in df.groupby('group',sort=False):
        if block.category.nunique()==1: reps.append(block.index[0])
        else: df.loc[block.index,'split']='label_conflict'
    rng=np.random.default_rng(42)
    for cls in classes:
        ids=np.array([i for i in reps if rows[i]['category']==cls])
        rng.shuffle(ids)
        first=round(.7*len(ids));second=round(.85*len(ids))
        for name,subset in zip(('train','val','test'),np.split(ids,[first,second])): df.loc[subset,'split']=name
    keep=df[df.split.isin(['train','val','test'])]
    if keep.group.duplicated().any() or keep.pixel_sha256.duplicated().any(): raise ValueError('Duplicate across retained data')
    train=pixels[df.split=='train'].astype(np.float64)/255
    cache_tmp=CACHE.with_suffix('.tmp.npy');np.save(cache_tmp,pixels);cache_tmp.replace(CACHE)
    info=dict(classes=classes,paths=df.path.tolist(),splits={k:df.index[df.split==k].tolist() for k in ('train','val','test')},
              mean=train.mean((0,1,2)).tolist(),std=train.std((0,1,2)).tolist(),seed=42,size=64,
              cache_file=CACHE.name,focus_families=[['DenseResidential','MediumResidential','SparseResidential'],['Industrial','Commercial']],
              archive_sha256=sha256file(args.zip),
              cache_sha256=sha256file(CACHE))
    data=json.dumps(info,indent=2).encode()
    manifest=OUT/'manifest.json'
    if manifest.exists() and manifest.read_bytes()!=data: raise ValueError('Existing AID manifest differs')
    manifest.write_bytes(data)
    df.to_csv(OUT/'inventory.csv',index_label='id')
    pd.crosstab(df.category,df.split).to_csv(OUT/'split_counts.csv')
    pd.DataFrame(edges,columns=['id','matched_id','method','hash_distance','mae_0_255']).to_csv(OUT/'duplicate_pairs.csv',index=False)
    summary=dict(archive=str(args.zip.name),images=len(df),classes=classes,source_modes=df['mode'].value_counts().to_dict(),
                 source_sizes={f'{w}x{h}':int(n) for (w,h),n in df.groupby(['width','height']).size().items()},splits=df.split.value_counts().to_dict(),
                 duplicate_edges=len(edges),identical_pixels=len(df)-df.pixel_sha256.nunique(),
                 manifest_sha256=hashlib.sha256(data).hexdigest(),mean=info['mean'],std=info['std'])
    (OUT/'preparation.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(summary,flush=True)


def sha256file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for piece in iter(lambda:f.read(8*1024*1024),b''):h.update(piece)
    return h.hexdigest()


if __name__=='__main__': main()
