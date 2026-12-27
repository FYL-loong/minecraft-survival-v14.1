"""Train a compact foreground hazard predictor. The test fold never sets thresholds."""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from horizon.risk import RiskNet
from horizon.risk_data import TARGETS


def assemble(folders):
    groups={}
    sources={}
    for folder in folders:
        for seed, row in json.loads((folder/'index.json').read_text()).items():
            if seed in sources:
                raise ValueError('Duplicate training/evaluation world')
            sources[seed]=row
            if row['rows']:
                groups.setdefault(row['split'],[]).append(folder/(seed+'.npz'))
    return sources,groups


def load(files,device,temporal=False):
    data=[]
    for f in files:
        with np.load(f,allow_pickle=False) as z:
            data.append((z['x'][:,:,:,:6 if temporal else 3],z['y']))
    x,y=(torch.from_numpy(np.concatenate(col,axis=0)).to(device) for col in zip(*data))
    return x,y.float()


def ap(y,p):
    # Group ties to avoid depending on world or chronological order.
    order=np.argsort(-p,kind='stable')
    end=np.r_[np.flatnonzero(np.diff(p[order])),len(p)-1]
    tp=y[order].astype(np.float64).cumsum()[end]
    return float(((tp/(1+end))*np.diff(np.r_[0.,tp])).sum()/max(1.,tp[-1]))


def limits(y,p):
    """At most 0.1% false positives per target on the calibration fold."""
    cut=[]
    for truth,probs in zip(y.T,p.T):
        negatives=np.sort(probs[truth==0])
        k=len(negatives)//1000
        cut.append(float(np.nextafter(negatives[-1-k],np.float32(2.))))
    return cut


def score(y,p,cut):
    result={'rows':len(y)}
    for name,truth,probs,threshold in zip(TARGETS,y.T,p.T,cut):
        result[name]={'ap':round(ap(truth,probs),5),'positives':int(truth.sum()),
                      'alerts':int((probs>=threshold).sum()),
                      'hits':int(((probs>=threshold)&(truth==1)).sum())}
    flags=(p>=np.array(cut)).any(1)
    events=y.any(1)
    result['any']={'positives':int(events.sum()),'alerts':int(flags.sum()),
                   'hits':int((flags&events).sum()),
                   'fpr':float(flags[~events].mean()) if (~events).any() else None}
    return result


@torch.no_grad()
def predict(model,dataset):
    x,y=dataset
    model.eval()
    p=torch.cat([model(b).sigmoid() for b in x.split(512)])
    return y.cpu().numpy(),p.cpu().numpy()


def train(args):
    torch.set_num_threads(1)
    device=args.device
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.095)
        torch.set_float32_matmul_precision('high')
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    sources,groups=assemble(args.data)
    (out/'sources.json').write_text(json.dumps(sources,indent=1)+'\n')
    x,y=load(groups['train'],device,args.temporal)
    cal=load(groups['cal'],device,args.temporal)
    torch.manual_seed(args.seed)
    model=RiskNet(args.temporal).to(device).to(memory_format=torch.channels_last)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    steps=(len(x)+args.batch-1)//args.batch
    sched=torch.optim.lr_scheduler.OneCycleLR(optimizer,args.lr,args.epochs*steps,pct_start=.09)
    pos_weight=(1/y.mean(0).clamp_min(.001)).sqrt().clamp(max=18.)
    summary={'seed':args.seed,'epochs':args.epochs,'lr':args.lr,'batch':args.batch,
             'temporal':args.temporal,
             'parameters':sum(p.numel() for p in model.parameters()),
             'train':{'rows':len(y),'positives':y.sum(0).tolist()},
             'split':{name:len(files) for name,files in groups.items()},'curve':[]}
    print(summary,flush=True)
    best=-1.
    for epoch in range(args.epochs):
        model.train()
        losses=[]
        for idx in torch.randperm(len(x),device=device).split(args.batch):
            a=x[idx].float()
            # Mirror terrain, varying exposure without destroying channel ratios.
            flip=torch.rand((len(a),1,1,1),device=device)<.5
            a=torch.where(flip,a.flip(2),a)
            a=(a*torch.empty_like(flip,dtype=a.dtype).uniform_(.80,1.20)).clamp_(0,255)
            logits=model(a)
            loss=F.binary_cross_entropy_with_logits(logits,y[idx],pos_weight=pos_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            sched.step()
            losses.append(loss.detach())
        truth,probs=predict(model,cal)
        aps=[ap(t,p) for t,p in zip(truth.T,probs.T)]
        row={'epoch':epoch+1,'loss':round(float(torch.stack(losses).mean()),6),
             'cal_ap':[round(x,5) for x in aps]}
        summary['curve'].append(row)
        print(row,flush=True)
        if sum(aps)>best:
            best=sum(aps)
            state=copy.deepcopy(model.state_dict())
            summary['selected_epoch']=epoch+1
    model.load_state_dict(state)
    truth,probs=predict(model,cal)
    cut=limits(truth,probs)
    summary['thresholds']=cut
    summary['cal']=score(truth,probs,cut)
    torch.save({'state':model.cpu().state_dict(),'thresholds':cut,
                'temporal':args.temporal},out/'risk.pt')
    summary['sha256']=sha256((out/'risk.pt').read_bytes()).hexdigest()
    # The submission runs in CPU float32. Recheck the locked weights in
    # that precision so that the evidence viewer can match every decision.
    del x,y,cal
    for key in ('test','field_test'):
        if key in groups and not args.dry:
            truth,probs=predict(model,load(groups[key],'cpu',args.temporal))
            summary[key]=score(truth,probs,cut)
            water=[]
            for file in groups[key]:
                with np.load(file,allow_pickle=False) as z:
                    water.append(z['blue'])
            mask=np.concatenate(water)
            summary[key]['v8_water_pixel_rule']={'alerts':int(mask.sum()),
                                                'hits':int(truth[mask,0].sum())}
            print(key,summary[key])
    if device=='cuda':
        summary['gpu_peak_mib']=torch.cuda.max_memory_reserved()//(1024**2)
    (out/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('data',nargs='+',type=Path)
    p.add_argument('--device',default='cuda')
    p.add_argument('--dry',action='store_true',help='Train and calibrate without test metrics')
    p.add_argument('--temporal',action='store_true')
    p.add_argument('--epochs',type=int,default=14)
    p.add_argument('--batch',type=int,default=384)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--seed',type=int,default=1250)
    train(p.parse_args())
