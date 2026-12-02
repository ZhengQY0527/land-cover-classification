"""Package the public project, audited results and four verified inference checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile


def read(path):return json.loads(path.read_bytes())


def build(project,results,output):
    profiles=[
        ('eurosat-standard',results,'consensus_42/standard_validated.pt','cls_only','standard','EuroSAT'),
        ('eurosat-geo-r',results/'geographic_42','distance_42/control.pt','C','R','EuroSAT-geo'),
        ('aid-consensus',results/'aid_42','consensus_42/consensus_validated.pt','consensus','consensus','AID'),
        ('aid-cnn',results/'aid_42','B_42/best.pt','B','B','AID')]
    verified=read(results/'final_42/verification.json')
    if not (project/'reports/final_42/遥感地物空间关系建模_项目结题报告.pdf').is_file():
        raise ValueError('Expected the prepared project directory with published reports')
    registry={};ledger={}
    temp=output.with_suffix('.tmp')
    with ZipFile(temp,'w',compression=ZIP_DEFLATED,compresslevel=5) as archive:
        def add(name,raw):
            if name in ledger: raise ValueError(f'Duplicate archive entry: {name}')
            archive.writestr(name,raw);ledger[name]=hashlib.sha256(raw).hexdigest()
        files=sorted(project.glob('*.py'))+[project/n for n in ['README.md','requirements.txt','.gitignore']]
        files+=sorted(p for p in (project/'reports').rglob('*') if p.is_file() and p.suffix in
                      ('.json','.csv','.png','.gz','.pdf'))
        for p in files:add(p.relative_to(project).as_posix(),p.read_bytes())
        for name,folder,path,group,arm,study in profiles:
            info=read(folder/'manifest.json');ck=(folder/path).read_bytes()
            digest=hashlib.sha256(ck).hexdigest()
            manifest=hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest()
            if digest!=verified[study]['checkpoint_hashes'][arm] or manifest!=verified[study]['manifest']:
                raise ValueError(f'Unverified checkpoint {name}')
            add(f'release_models/{name}.pt',ck)
            registry[name]=dict(weight=name+'.pt',sha256=digest,manifest=manifest,group=group,
                                classes=info['classes'],mean=info['mean'],std=info['std'],
                                resize='lanczos' if study=='AID' else 'native64')
        add('release_models/models.json',json.dumps(registry,indent=2).encode())
        archive.writestr('SHA256SUMS.txt',''.join(f'{h}  {n}\n' for n,h in sorted(ledger.items())))
    with ZipFile(temp) as archive:
        if archive.testzip():raise ValueError('Release CRC check failed')
        for n,h in ledger.items():
            if hashlib.sha256(archive.read(n)).hexdigest()!=h:raise ValueError(n)
    temp.replace(output)
    print(f'{len(ledger)} verified files, {output.stat().st_size:,} bytes')


if __name__=='__main__':
    base=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=base)
    p.add_argument('--results',type=Path,default=base/'results')
    p.add_argument('--output',type=Path,default=base.parent/'land-cover-classification-final.zip')
    args=p.parse_args();build(args.project,args.results,args.output)
