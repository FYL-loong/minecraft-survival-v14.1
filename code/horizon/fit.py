"""Balanced temporal imitation, held-out evaluation and a matched memory ablation."""
import argparse
import json
from pathlib import Path
import time
import torch
import torch.nn.functional as F

from horizon.policy import N, Temporal, history, restore, save


class Bank:
    def __init__(self,dirs,split,device):
        tokens,labels,lower=[],[],[]
        offset=0
        for d in dirs:
            z=torch.load(Path(d)/(split+'.pt'),weights_only=True,map_location='cpu')
            starts=torch.tensor(z['starts'])
            assert starts[0]==0 and starts[-1]==len(z['labels'])==len(z['tokens'])
            lo=torch.repeat_interleave(starts[:-1],starts[1:]-starts[:-1])
            lower.append(lo+offset)
            labels.append(z['labels'])
            tokens.append(z['tokens'])
            offset+=len(lo)
        self.tokens=torch.cat(tokens).to(device)
        self.labels=torch.cat(labels).to(device)
        self.lower=torch.cat(lower).to(device)
        self.ids=torch.arange(offset,device=device)
        freq=torch.bincount(self.labels,minlength=N).float()
        scale=(freq[self.labels]/offset).pow(-.36).clamp_max(12)
        self.weights=.6+.4*scale/scale.mean()
        assert (self.tokens[self.ids,self.labels-2*N]>.5).all()

    def batch(self,ids):
        return history(self.tokens,self.lower,ids),self.labels[ids]

    def sample(self,count):
        return self.batch(torch.multinomial(self.weights,count,replacement=True))


def prior(x):
    return x[:,-1,-N:].float().masked_fill(x[:,-1,-2*N:-N]<.5,-1e8)


def loss(net,x,y,drop_history=True):
    if drop_history:
        choose=torch.rand(len(x),1,1,device=x.device)<.08
        x=torch.where(choose,x[:,-1:,:],x)
    logits,_=net(x)
    ref=prior(x)
    kd=F.kl_div(logits.log_softmax(-1),ref.softmax(-1),reduction='batchmean')
    return F.cross_entropy(logits,y)+.065*kd


@torch.no_grad()
def metrics(net,ds,bs=512):
    net.eval()
    stats={}
    for ids in ds.ids.split(bs):
        x,y=ds.batch(ids)
        estimates={'v8':prior(x),'temporal':net(x)[0],
                   'current_only':net(x[:,-1:,:].expand_as(x))[0]}
        for k,z in estimates.items():
            counts=stats.setdefault(k,dict(n=0,nll=0.,hits=0,changed=0))
            counts['n']+=len(ids)
            counts['nll']+=F.cross_entropy(z,y,reduction='sum').item()
            counts['hits']+=int((z.argmax(-1)==y).sum())
            counts['changed']+=int((z.argmax(-1)!=estimates['v8'].argmax(-1)).sum())
    for row in stats.values():
        row['accuracy']=round(row['hits']/row['n'],6)
        row['nll']=round(row['nll']/row['n'],6)
    return stats


def fit(args):
    dst=args.dest
    dst.mkdir(exist_ok=False,parents=True)
    (dst/'config.json').write_text(json.dumps(vars(args),default=str,indent=2)+'\n')
    device=args.device
    torch.manual_seed(7418)
    train=Bank(args.data,'train',device)
    val=Bank(args.data,'val',device)
    net=(restore(args.start,device) if args.start else Temporal().to(device))
    print('Parameters',sum(p.numel() for p in net.parameters()),'train',len(train.ids),
          'validation',len(val.ids),flush=True)
    opt=torch.optim.AdamW([p for k,p in net.named_parameters() if not k.startswith('critic.')],
                           lr=args.lr,weight_decay=.015,betas=(.9,.98))
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=args.lr,pct_start=.08,
                    total_steps=args.epochs*((len(train.ids)+args.batch-1)//args.batch),
                    cycle_momentum=False)
    t=time.time()
    best=float('inf')
    for epoch in range(1,args.epochs+1):
        net.train()
        total=0.
        # Each training target appears once. Additional draws upweight infrequent actions.
        order=torch.randperm(len(train.ids),device=device)
        extra=torch.multinomial(train.weights,len(order)//4+1,replacement=True)
        start=0
        for ids in order.split(args.batch):
            count=len(ids)//4
            x,y=train.batch(torch.cat((ids,extra[start:start+count])))
            start+=count
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',enabled=device=='cuda',dtype=torch.bfloat16):
                objective=loss(net,x,y)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.8,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            total+=float(objective)*len(y)
        result=metrics(net,val)
        row=dict(epoch=epoch,training_loss=round(total/(len(order)+start),6),
                 samples=len(order)+start,elapsed=round(time.time()-t,2),**result)
        with (dst/'metrics.jsonl').open('a') as f:
            print(json.dumps(row),file=f)
        print(json.dumps(row),flush=True)
        if result['temporal']['nll']<best:
            save(net,dst/'best.pt','imitation')
            best=result['temporal']['nll']
            (dst/'best.json').write_text(json.dumps(row,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('data',nargs='+')
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--batch',type=int,default=320)
    p.add_argument('--lr',type=float,default=.00012)
    p.add_argument('--device',default='cuda')
    p.add_argument('--start',type=Path)
    fit(p.parse_args())
