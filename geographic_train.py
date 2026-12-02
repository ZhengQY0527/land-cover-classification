"""Train the fixed-grid backbone from random initialization on the geographic split."""
import hashlib
import json
import math

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from data import CLASSES,read_image
from geographic_split import OUT,ROOT
from models import Classifier
from consensus_trial import save


def cache(info,split,device):
    paths=info['splits'][split]
    pixels=np.stack([np.asarray(read_image(ROOT/'data'/p)) for p in paths])
    labels=[CLASSES.index(p.split('/')[-2]) for p in paths]
    x=torch.from_numpy(pixels).to(device).permute(0,3,1,2)
    return x,torch.tensor(labels,device=device)


def main():
    torch.set_num_threads(3); torch.manual_seed(42)
    device=torch.device('cuda')
    raw=(OUT/'manifest.json').read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    info=json.loads(raw); dest=OUT/'C_42';dest.mkdir(exist_ok=True)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    config=dict(seed=42,epochs=100,batch=64,manifest=digest,precision=str(dtype),optimizer='AdamW',lr=.0003)
    train,y=cache(info,'train',device); val,vy=cache(info,'val',device)
    fit_cached('C',info,train,y,val,vy,config,dest,device,dtype)


def fit_cached(group,info,train,y,val,vy,config,dest,device,dtype):
    digest=config['manifest']
    num_classes=len(info['classes'])
    mean=torch.tensor(info['mean'],device=device).view(1,3,1,1)
    std=torch.tensor(info['std'],device=device).view(1,3,1,1)
    grid=torch.arange(4096,device=device).reshape(64,64)
    transforms=torch.stack([g.rot90(k,(0,1)).flatten() for g in (grid,grid.flip([1])) for k in range(4)])
    model=Classifier(group,num_classes=num_classes).to(device=device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.05,fused=True)
    best=-1.;rows=[];last=dest/'last.pt'
    if last.exists():
        ck=torch.load(last,map_location=device,weights_only=True)
        if ck['config']!=config: raise ValueError('Geographic resume configuration differs')
        model.load_state_dict(ck['state']);opt.load_state_dict(ck['optimizer'])
        best=ck['best'];rows=ck['history']
    for epoch in range(len(rows),100):
        rng=torch.Generator(device=device).manual_seed(42000+epoch)
        factor=(epoch+1)/5 if epoch<5 else .5*(1+math.cos(math.pi*(epoch-4)/95))
        opt.param_groups[0]['lr']=.0003*max(factor,.001)
        model.train();loss_sum=torch.zeros((),device=device)
        for ids in torch.randperm(len(y),device=device,generator=rng).split(64):
            codes=torch.randint(8,(len(ids),),generator=rng,device=device)
            pixels=train[ids].flatten(2).gather(2,transforms[codes,None,:].expand(-1,3,-1)).reshape(-1,3,64,64)
            x=((pixels.float().div_(255)-mean)/std).contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=dtype,enabled=dtype!=torch.float32):
                out=model(x)
                loss=torch.nn.functional.cross_entropy(out,y[ids])
            loss.backward();opt.step()
            loss_sum+=loss.detach()*len(ids)
        model.eval()
        with torch.inference_mode():
            pred=torch.cat([model((x.float()/255-mean)/std).argmax(1) for x in val.split(96)]).cpu().numpy()
        target=vy.cpu().numpy()
        metric=float(f1_score(target,pred,labels=range(num_classes),average='macro',zero_division=0))
        rows.append(dict(epoch=epoch+1,train_loss=float(loss_sum/len(y)),val_f1=metric,val_hits=int((target==pred).sum())))
        if metric>best:
            best=metric
            save(dict(state=model.state_dict(),group=group,num_classes=num_classes,seed=42,manifest=digest,epoch=epoch+1),dest/'best.pt')
        save(dict(state=model.state_dict(),optimizer=opt.state_dict(),config=config,best=best,history=rows),last)
        pd.DataFrame(rows).to_csv(dest/'history.csv',index=False)
        print(rows[-1],flush=True)
    (dest/'complete.json').write_text(json.dumps(dict(config=config,best_val_f1=best)),encoding='utf8')


if __name__=='__main__': main()
