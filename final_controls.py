"""Paired AID robust training controls starting from the locked 100-epoch backbones."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

from aid_prepare import OUT as AID,ROOT,sha256file

OUT=ROOT/'results/final_42'


def main():
    proof=json.loads((AID/'evaluation.json').read_bytes())
    OUT.mkdir(parents=True,exist_ok=True)
    stages=[('warm','finetune_robust.py',['--interpolate'],'patch_readout_42/Q_full_step.pt'),
            ('first','hierarchy_trial.py',['--control-only'],'hierarchy_42/control.pt'),
            ('second','hierarchy_trial.py',['--control-only','--distance'],'distance_42/control.pt')]
    protocol=dict(seed=42,dataset='AID',manifest=proof['manifest'],groups=['B','C'],epochs=[1,3,3],
                  data_rng='reset CPU and CUDA seed after building each backbone; random.seed(42) for image transforms',
                  selection='full first step, then maximum validation clean + block hits (ties: clean hits, earliest epoch)',
                  sources={g:proof['weights'][g]['sha256'] for g in ['B','C']})
    p=OUT/'matched_protocol.json'
    if p.exists() and json.loads(p.read_bytes())!=protocol: raise ValueError('Existing control protocol differs')
    p.write_text(json.dumps(protocol,indent=2),encoding='utf8')
    for group in protocol['groups']:
        dest=OUT/f'matched_{group}'
        for name,digest in [('manifest.json',protocol['manifest']),(f'{group}_42/best.pt',protocol['sources'][group])]:
            src=AID/name; target=dest/name
            if sha256file(src)!=digest: raise ValueError(f'Unexpected source {src}')
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists(): shutil.copyfile(src,target)
            if sha256file(target)!=digest: raise ValueError(f'Invalid copy {target}')
        for tag,script,flags,relative in stages:
            checkpoint=dest/relative;done=dest/f'{tag}.done'
            if done.exists() and checkpoint.is_file() and done.read_text()==sha256file(checkpoint): continue
            print(group,tag,flush=True)
            with (dest/f'{tag}.log').open('a',encoding='utf8') as log:
                subprocess.run([sys.executable,'-u',str(ROOT/script),'--results',str(dest),
                                '--matched-backbone',group,*flags],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            done.write_text(sha256file(checkpoint))


if __name__=='__main__':main()
