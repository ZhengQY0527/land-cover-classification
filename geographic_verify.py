"""Check published patch centers and RGB identity against original GeoTIFF ZIP byte windows."""
import argparse
import io
import math
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen

import numpy as np
import pandas as pd
import tifffile
from scipy.stats import spearmanr

from data import CLASSES,read_image
from geographic_split import OUT,ROOT


def utm(lat,lon,zone):
    """Forward WGS84 UTM series; EuroSAT samples lie in northern UTM zones."""
    a=6378137.; e=0.0066943799901413165; ep=e/(1-e); k=.9996
    phi=math.radians(lat); s=math.sin(phi); c=math.cos(phi); t=math.tan(phi)**2
    n=a/math.sqrt(1-e*s*s); cc=ep*c*c; aa=c*math.radians(lon-(6*zone-183))
    m=a*((1-e/4-3*e**2/64-5*e**3/256)*phi-(3*e/8+3*e**2/32+45*e**3/1024)*math.sin(2*phi)
         +(15*e**2/256+45*e**3/1024)*math.sin(4*phi)-35*e**3/3072*math.sin(6*phi))
    x=500000+k*n*(aa+(1-t+cc)*aa**3/6+(5-18*t+t*t+72*cc-58*ep)*aa**5/120)
    y=k*(m+n*math.tan(phi)*(aa*aa/2+(5-t+9*cc+4*cc**2)*aa**4/24
                             +(61-58*t+t*t+600*cc-330*ep)*aa**6/720))
    return x,y


def members(data):
    pos=0
    while (pos:=data.find(b'PK\x03\x04',pos))>=0 and pos+30<=len(data):
        head=struct.unpack_from('<4s5H3I2H',data,pos)
        _,_,flags,method,_,_,crc,size,_,namelen,extra=head
        name=data[pos+30:pos+30+namelen]
        start=pos+30+namelen+extra;pos+=4
        if not name.startswith(b'EuroSAT_MS/') or not name.endswith(b'.tif') or flags&8 or start+size>len(data):
            continue
        raw=data[start:start+size]
        if method==8: raw=zlib.decompress(raw,-15)
        if zlib.crc32(raw)!=crc: raise ValueError('TIFF CRC mismatch')
        yield Path(name.decode()),raw
        pos=start+size


def reference_windows():
    """Fetch one TIFF per class using the official ZIP directory and bounded HTTP ranges."""
    folder=ROOT/'data/geo_reference'
    folder.mkdir(exist_ok=True)
    url='https://zenodo.org/records/7711810/files/EuroSAT_MS.zip'
    def fetch(start,end):
        req=Request(f'{url}?geo_window={start}',headers={'Range':f'bytes={start}-{end}','User-Agent':'EuroSAT-coordinate-audit/1'})
        with urlopen(req,timeout=120) as response:
            if response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                raise ValueError('Server did not honor the requested ZIP window')
            data=response.read(end-start+2)
            if len(data)!=end-start+1: raise ValueError('Incomplete ZIP window')
            return data
    # Published v2 archive length from Content-Range; offsets checked against EOCD.
    length=2065402329
    end=fetch(length-128,length-1)
    pos=end.rfind(b'PK\x05\x06')
    if pos<0: raise ValueError('Missing ZIP end record')
    _,_,_,_,_,size,offset,_=struct.unpack_from('<4s4H2IH',end,pos)
    directory=fetch(offset,offset+size-1)
    selected=[];pos=0
    while pos<len(directory):
        h=struct.unpack_from('<4s6H3I5H2I',directory,pos)
        if h[0]!=b'PK\x01\x02': raise ValueError('Invalid central directory')
        name=Path(directory[pos+46:pos+46+h[10]].decode())
        pos+=46+sum(h[10:13])
        if name.parent.name in CLASSES and name.name==name.parent.name+'_1.tif':
            selected.append((name,h[16],h[8]))
    if len(selected)!=10: raise ValueError('Expected one reference TIFF per class')
    def download(item):
        name,start,size=item; dest=folder/(name.stem+'.bin')
        if not dest.exists():
            data=fetch(start,start+size+300)
            if name not in [k for k,v in members(data)]: raise ValueError(f'Incomplete TIFF: {name}')
            dest.write_bytes(data)
        return dest
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(download,selected))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('windows',type=Path,nargs='*')
    p.add_argument('--fetch-samples',action='store_true')
    args=p.parse_args()
    coords=pd.read_csv(OUT/'locations.csv').set_index('path')
    rows=[]
    windows=args.windows+(reference_windows() if args.fetch_samples else [])
    for window in windows:
        for name,raw in members(window.read_bytes()):
            path='EuroSAT_RGB/'+name.parent.name+'/'+name.stem+'.jpg'
            entry=coords.loc[path]
            with tifffile.TiffFile(io.BytesIO(raw)) as tif:
                meta=tif.geotiff_metadata
                scale=meta['ModelPixelScale']; tie=meta['ModelTiepoint']
                x,y=utm(entry.latitude,entry.longitude,int(meta['ProjectedCSTypeGeoKey'])-32600)
                distance=math.hypot(x-(tie[3]+(32-tie[0])*scale[0]),y-(tie[4]-(32-tie[1])*scale[1]))
                ms=tif.asarray()[:,:,[3,2,1]].astype(float)
            rgb=np.asarray(read_image(ROOT/'data'/path),dtype=float)
            rho=float(spearmanr(rgb.mean(2).flatten(),ms.mean(2).flatten()).statistic)
            rows.append((path,window.name,distance,rho))
    frame=pd.DataFrame(rows,columns=['path','window','center_error_m','luminance_spearman']).drop_duplicates('path')
    frame.to_csv(OUT/'coordinate_check.csv',index=False)
    print(frame.describe().to_string(),flush=True)
    if len(frame)<10 or frame.center_error_m.max()>30 or frame.luminance_spearman.median()<.85:
        raise ValueError('Review the source coordinate or image alignment')


if __name__=='__main__': main()
