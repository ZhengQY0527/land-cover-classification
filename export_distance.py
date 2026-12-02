"""Verify CLS-only final-layer equivalence before exporting the deployment checkpoint."""
import json
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
from data import Images
from models import Classifier, DistanceEncoder
from hierarchy_trial import RESULTS, ROOT

OUT=RESULTS/"distance_42"


@torch.inference_mode()
def main():
    ck=torch.load(OUT/"distance.pt",map_location="cpu",weights_only=True)
    compact=Classifier("distance").cuda().eval()
    state=dict(ck["state"])
    unused=state.pop("layers.3.distance_bias",None)
    if unused is not None:
        assert unused.count_nonzero()==0
    compact.load_state_dict(state)
    full=Classifier("distance").cuda().eval()
    full.layers[-1]=DistanceEncoder(128).cuda().eval()
    full.load_state_dict({**state,"layers.3.distance_bias":torch.zeros(4,8)})
    baseline=Classifier("C").cuda().eval()
    ctl=torch.load(OUT/"control.pt",map_location="cpu",weights_only=True)
    baseline.load_state_dict(ctl["state"])
    lean=Classifier("cls_only").cuda().eval()
    lean.load_state_dict(ctl["state"])
    info=json.loads((RESULTS/"manifest.json").read_bytes())
    rows=[]
    for name,left,right in [("control",baseline,lean),("distance",full,compact)]:
        error=0.
        changed=0
        for x,y,_ in DataLoader(Images(ROOT/"data",info,"val"),batch_size=64):
            x=x.cuda()
            a,b=left(x),right(x)
            changed+=int((a.argmax(1)!=b.argmax(1)).sum())
            error=max(error,float((a-b).abs().max()))
        la,lmap=left(x,explain=True)
        ra,rmap=right(x,explain=True)
        map_diff=float((lmap-rmap).abs().max())
        assert changed==0 and error<.001 and map_diff<1e-4
        rows.append([name,changed,error,map_diff])
    pd.DataFrame(rows,columns=["group","changed_val_predictions","max_logit_diff","last_batch_rollout_diff"]).to_csv(OUT/"equivalence.csv",index=False)
    torch.save({**ck,"state":state},OUT/"distance_inference.pt")
    bias=[(i,h,d,float(v)) for i,layer in enumerate(compact.layers[:-1]) for h,head in enumerate(layer.distance_bias) for d,v in enumerate(head)]
    pd.DataFrame(bias,columns=["layer","head","distance","bias"]).to_csv(OUT/"learned_bias.csv",index=False)


if __name__=="__main__":
    main()
