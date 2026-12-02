"""Classify one RGB scene using a checkpoint from the final project bundle."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image,ImageOps
from torchvision.transforms import functional as F

from models import Classifier


@torch.inference_mode()
def predict(bundle,name,image_path,device='cpu'):
    record=json.loads((bundle/'models.json').read_bytes())[name]
    weight=bundle/record['weight']
    if hashlib.sha256(weight.read_bytes()).hexdigest()!=record['sha256']:
        raise ValueError('Checkpoint fingerprint differs from models.json')
    ck=torch.load(weight,map_location='cpu',weights_only=True)
    if ck['manifest']!=record['manifest']:raise ValueError('Incompatible preprocessing manifest')
    model=Classifier(record['group'],num_classes=len(record['classes'])).eval().to(device)
    model.load_state_dict(ck['state'])
    with Image.open(image_path) as src:
        im=ImageOps.exif_transpose(src).convert('RGB')
        if record['resize']=='lanczos':
            im=im.resize((64,64),Image.Resampling.LANCZOS)
        elif im.size!=(64,64):
            raise ValueError('The EuroSAT profiles expect a native 64 x 64 RGB image')
        x=F.normalize(F.to_tensor(im),record['mean'],record['std'])
    scores=model(x.unsqueeze(0).to(device)).softmax(1)[0].cpu()
    values,indices=scores.topk(3)
    return [{'class':record['classes'][int(i)],'score':float(v)} for i,v in zip(indices,values)]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',required=True,type=Path)
    parser.add_argument('--model',required=True,choices=['eurosat-standard','eurosat-geo-r','aid-consensus','aid-cnn'])
    parser.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent/'release_models')
    parser.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    args=parser.parse_args()
    print(json.dumps(predict(args.bundle,args.model,args.image,args.device),indent=2))
