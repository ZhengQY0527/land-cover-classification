"""Run the geographic replication with isolated artifacts and resumable stage boundaries."""
import argparse
import json
import subprocess
import sys

from geographic_split import OUT,ROOT


def run(name,script,*args):
    log=OUT/f'{name}_stage.log'
    print(f'Running {name}',flush=True)
    with log.open('a',encoding='utf8') as output:
        subprocess.run([sys.executable,'-u',str(ROOT/script),*map(str,args)],cwd=ROOT,stdout=output,
                       stderr=subprocess.STDOUT,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--after-backbone',action='store_true',help='Expect the 100-epoch completion record')
    args=p.parse_args()
    if not (OUT/'manifest.json').exists():
        subprocess.run([sys.executable,str(ROOT/'geographic_split.py')],cwd=ROOT,check=True)
    if not (OUT/'C_42/complete.json').exists():
        if args.after_backbone: raise ValueError('The backbone has not completed all 100 epochs')
        run('backbone','geographic_train.py')
    digest=json.loads((OUT/'split.json').read_bytes())['manifest_sha256']
    done=json.loads((OUT/'C_42/complete.json').read_bytes())['config']
    if done['epochs']!=100 or done['manifest']!=digest: raise ValueError('Unexpected backbone protocol')
    # Mark only after an entire stage exits successfully. A failed short stage can be replayed.
    stages=[
        ('initial_robust','finetune_robust.py',['--interpolate','--results',OUT],'patch_readout_42/Q_full_step.pt'),
        ('hierarchy_control','hierarchy_trial.py',['--control-only','--results',OUT],'hierarchy_42/control.pt'),
        ('distance_control','hierarchy_trial.py',['--control-only','--distance','--results',OUT],'distance_42/control.pt'),
        ('readout','consensus_trial.py',['--standard-only','--resume','--results',OUT],'consensus_42/standard_validated.pt'),
        ('evaluation','geographic_evaluate.py',[],'evaluation.json')]
    for name,script,flags,output in stages:
        mark=OUT/f'{name}.done'
        if mark.exists():
            if mark.read_text()!=digest or not (OUT/output).is_file():
                raise ValueError(f'Completed stage {name} and its artifacts disagree')
            continue
        run(name,script,*flags)
        if not (OUT/output).is_file(): raise ValueError(f'Missing {name} output')
        mark.write_text(digest)
    print('Completed geographic replication',flush=True)


if __name__=='__main__': main()
