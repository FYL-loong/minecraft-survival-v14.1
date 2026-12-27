"""Offline supervision on scripted field trajectories. No policy runs or test inputs."""
import json
import math
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .net import PassageNet,inputs


def read(path,expected):
    with np.load(path) as data:
        meta=json.loads(str(data['meta']))
        trace=meta['trace']
        raw=data['frames']
        images=((raw[:,::2,::2].astype(np.uint16)+raw[:,1::2,::2]+raw[:,::2,1::2]
                 +raw[:,1::2,1::2])//4).astype('uint8')
    assert meta['seed']==expected and meta['source']=='field-script' and meta['action_repeat']==8
    rows=[]
    for i,(s,n) in enumerate(zip(trace,trace[1:])):
        if (not n['alive'] or n['ticks']-s['ticks']!=8 or n['goal']!='travel'
            or min(n['air'],s['air'])<299 or abs(n['yaw']-s['yaw'])>1
            or n['macro'] not in ('forward','forward_jump','sprint_jump')):
            continue
        view,state=inputs(trace[i-1] if i else None,s,images[i-1],images[i])
        dist=math.hypot(n['x']-s['x'],n['z']-s['z'])
        rows.append((view,state,int(n['macro']!='forward'),int(dist<.45)))
    info=dict(seed=expected,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),frames=len(trace),
              ticks=trace[-1]['ticks'],examples=len(rows),blocked=sum(r[3] for r in rows))
    return rows,info


def metrics(logits,actions,y):
    result={}
    for a in [0,1]:
        p=logits[actions==a].sigmoid().cpu().numpy()
        t=y[actions==a].cpu().numpy().astype(int)
        ranked=t[np.argsort(-p)]
        tp=ranked.cumsum()
        result[['walk','jump'][a]]=dict(n=len(t),blocked=int(t.sum()),rate=float(t.mean()),
            auc=float(tp[ranked==0].mean()/max(1,t.sum())),
            ap=float((tp/np.arange(1,len(t)+1))[ranked==1].mean()),
            thresholds={str(b):[int(t[p>=b].sum()),int((p>=b).sum())] for b in [.45,.55,.65,.75,.85,.9]})
    return result


def train(old,new,dest,baseline=False):
    torch.manual_seed(2026)
    torch.backends.cudnn.deterministic=True
    try:
        torch.zeros(1,device='cuda')
        device='cuda'
    except (RuntimeError,AssertionError):
        device='cpu'
        torch.set_num_threads(6)
    print('training on',device,flush=True)
    dest.mkdir(exist_ok=True,parents=True)
    train,val=[],[]
    log=dict(worlds=[],epochs=[],device=device)
    sources=[(old,750001000,48,40)]
    if not baseline:
        # The old collector's holdout field assumes only its original seed range.
        # The new block has an independent split, fixed before simulation.
        sources.append((new,781001000,24,20))
    for folder,start,count,split in sources:
        for i in range(count):
            seed=start+i
            rows,info=read(folder/f'seed_{seed}.npz',seed)
            info['split']='train' if i<split else 'valid'
            log['worlds'].append(info)
            (train if i<split else val).extend(rows)
        print('loaded',folder,len(train),len(val),flush=True)
    x,s,a,y=[torch.as_tensor(np.array(v),device=device,dtype=dtype) for v,dtype in
             zip(zip(*(train+val)),[torch.uint8,torch.float32,torch.long,torch.float32])]
    n=len(train)
    del train,val
    model=PassageNet().to(device=device,memory_format=torch.channels_last)
    log['parameters']=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.015)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,16)
    best=-1.
    for epoch in range(16):
        model.train()
        for ids in torch.randperm(n,device=device).split(160):
            view=x[ids]
            if torch.rand(()).item()<.5:
                view=view.flip(2)
            aux=s[ids].clone()
            drop=torch.rand(len(ids),device=device)<.28
            aux[drop,1:]=0.
            view[drop,:,:,3:]=view[drop,:,:,:3]
            z=model(view,aux).gather(1,a[ids,None])[:,0]
            loss=F.binary_cross_entropy_with_logits(z,y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            pred=torch.cat([model(x[i:i+256],s[i:i+256]) for i in range(n,len(x),256)])
            report=metrics(pred.gather(1,a[n:,None])[:,0],a[n:],y[n:])
            log['epochs'].append(report)
            score=sum(d['ap'] for d in report.values())
            print(epoch+1,[(k,round(d['auc'],4),round(d['ap'],4)) for k,d in report.items()],flush=True)
            if score>best:
                best=score
                log['epoch']=epoch+1
                torch.save({k:v.cpu() for k,v in model.state_dict().items()},dest/'pass.pt')
        (dest/'train.json').write_text(json.dumps(log,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('old',type=Path)
    p.add_argument('new',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--baseline',action='store_true')
    args=p.parse_args()
    train(args.old,args.new,args.dest,args.baseline)
