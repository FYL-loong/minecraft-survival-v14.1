"""Online MineRL DAPG. Independent world-local context, clipped policy gradients and demonstration replay."""
import argparse
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import torch

from horizon.deck import plan
from horizon.fit import Bank,loss,metrics
from horizon.policy import N,WINDOW,features,push,restore,save
from mc_rl.models import to_tensors
from mc_rl.ppo import compute_gae,ppo_loss,RunningStd
from mc_rl.skill_model import load_skill_checkpoint
from mc_rl.skill_vec import CrossSubprocVecEnv
from mc_rl.task_env import as_batch


def update(net,opt,bank,collected,coef,device):
    # Rollouts keep the exact observations and finite windows seen by the acting policy.
    x=torch.stack([row[0] for row in collected])
    fields=torch.tensor([row[1:] for row in collected],device=device)
    actions,old_logp,adv,ret,labels=fields.T
    report=[]
    for _ in range(3):
        for ids in torch.randperm(len(x),device=device).split(80):
            batch=x[ids]
            z,v=net(batch)
            obj,info=ppo_loss(z,v,batch[:,-1,-2*N:-N]>.5,actions[ids].long(),old_logp[ids],
                              adv[ids],ret[ids],labels[ids].long(),.18,.35,.004,.20*coef)
            if info['approx_kl']>.026 and report:
                return report
            replay=loss(net,*bank.sample(128),drop_history=False)
            combined=obj+coef*replay
            opt.zero_grad(set_to_none=True)
            combined.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.8,error_if_nonfinite=True)
            opt.step()
            report.append(dict(**info,replay=float(replay.detach()),norm=float(norm)))
    return report


def run(a):
    torch.manual_seed(a.seed)
    device=a.device
    n=a.workers
    seeds=plan()['rl'][a.offset:a.offset+a.episodes]
    if len(seeds)!=a.episodes or a.episodes<n or a.updates*n*a.steps>20000:
        raise ValueError('Inconsistent per-run budget or seed range')
    out=a.dest
    out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_text(json.dumps(vars(a),default=str,indent=2)+'\n')
    bank=Bank(a.data,'train',device)
    val=Bank(a.data,'val',device)
    net=restore(a.init,device)
    base=load_skill_checkpoint('weights/expedition.pt',device=device)[0].eval()
    opt=torch.optim.AdamW([dict(params=net.critic.parameters(),lr=a.lr*6),
                          dict(params=[v for k,v in net.named_parameters()
                                       if not k.startswith('critic.')],lr=a.lr)],weight_decay=.002)
    def record(name,row):
        with (out/(name+'.jsonl')).open('a') as stream:
            print(json.dumps(row),file=stream)
    spec=dict(kind=a.env,privileged=True,expert=True,routed=True,pov_size=128,
              action_repeat=8,skill_shaping=True,launch_stagger=1.7 if a.env=='minerl' else 0,
              own_display=a.env=='minerl')
    env=CrossSubprocVecEnv(n,spec,sim_python=a.sim,cwd=str(Path.cwd()))
    obs=[None]*n
    labels=[-1]*n
    contexts=[deque(maxlen=WINDOW-1) for i in range(n)]
    count=ticks=started=ended=0
    last=[0]*n
    recent=np.zeros(n)
    std=RunningStd()
    t=time.monotonic()

    @torch.no_grad()
    def sequences(ids,observations,commit=False):
        tokens=features(base,to_tensors(as_batch(observations),device))
        return torch.stack([push(contexts[i],row,commit) for i,row in zip(ids,tokens)])

    @torch.no_grad()
    def bootstrap(i,ob):
        return float(net(sequences([i],[ob]))[1].item())

    try:
        for cycle in range(a.updates):
            net.eval()
            parts=[[] for i in range(n)]
            pending={}
            resetting=set()
            while True:
                ready=[]
                for i in range(n):
                    if i in pending or i in resetting or len(parts[i])>=a.steps:
                        continue
                    if obs[i] is not None:
                        ready.append(i)
                    elif started<len(seeds):
                        task=('survive_day','survive_day','torch','survive_day','hunt')[started%5]
                        seed=seeds[started]
                        started+=1
                        record('starts',dict(worker=i,task=task,seed=seed,cycle=cycle))
                        contexts[i].clear()
                        resetting.add(i)
                        env.reset_one(i,task,seed)
                if ready:
                    with torch.no_grad():
                        seq=sequences(ready,[obs[i] for i in ready],True)
                        z,v=net(seq)
                        dist=torch.distributions.Categorical(logits=z)
                        act=dist.sample()
                        lp=dist.log_prob(act)
                    for j,i in enumerate(ready):
                        label=labels[i]
                        if label>=0 and not obs[i]['mask'][label]:
                            label=-1
                        pending[i]=(seq[j].clone(),int(act[j]),float(lp[j]),float(v[j]),label)
                        env.step_one(i,int(act[j]))
                        count+=1
                if not pending and not resetting:
                    break
                received=env.poll(set(pending)|resetting,timeout=300.)
                if not received:
                    raise TimeoutError('No simulator response for 300 seconds')
                for i,response in received:
                    if i in resetting:
                        resetting.remove(i)
                        obs[i],labels[i]=response
                        if obs[i] is None:
                            raise RuntimeError('Failed to start '+str(i))
                        continue
                    ob,reward,done,info,teacher=response
                    if info.get('crash'):
                        raise RuntimeError('Simulator crash on lane '+str(i))
                    item=pending.pop(i)
                    ticks+=max(0,int(info['ticks'])-last[i])
                    last[i]=int(info['ticks'])
                    recent[i]=.992*recent[i]+reward
                    std.update(recent[i:i+1])
                    scaled=float(np.clip(reward/max(.5,std.std),-6.,6.))
                    if done:
                        if info.get('truncated'):
                            scaled+=.992*bootstrap(i,info['final_obs'])
                        record('episodes',dict(cycle=cycle,**info['episode']))
                        ended+=1
                        recent[i]=0.
                        last[i]=0
                    parts[i].append((*item,scaled,float(done)))
                    obs[i],labels[i]=ob,teacher

            collected=[]
            for i,part in enumerate(parts):
                if not part:
                    continue
                final=bootstrap(i,obs[i]) if obs[i] is not None else 0.
                adv,ret=compute_gae([r[5] for r in part],[r[3] for r in part],
                                    [r[6] for r in part],final,.992,.95)
                for row,x,y in zip(part,adv,ret):
                    collected.append((row[0],row[1],row[2],float(x),float(y),row[4]))
            if not collected:
                break
            coef=max(.30,.56*(.958**cycle))
            net.train()
            stats=update(net,opt,bank,collected,coef,device)
            report=dict(update=cycle+1,decisions=count,ticks=ticks,started=started,episodes=ended,
                        transitions=len(collected),minibatches=len(stats),bc_coef=round(coef,4),
                        elapsed=round(time.monotonic()-t,2))
            for k in stats[0]:
                report[k]=round(float(np.mean([s[k] for s in stats if k in s])),6)
            record('metrics',report)
            print(json.dumps(report),flush=True)
            save(net,out/'tmp.pt','dapg')
            (out/'tmp.pt').replace(out/'last.pt')
        (out/'validation.json').write_text(json.dumps(metrics(restore(out/'last.pt',device),val),
                                                       indent=2)+'\n')
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('init',type=Path)
    p.add_argument('data',nargs='+')
    p.add_argument('--sim',required=True)
    p.add_argument('--env',choices=('mock','minerl'),default='minerl')
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--updates',type=int,default=14)
    p.add_argument('--steps',type=int,default=80)
    p.add_argument('--episodes',type=int,default=20)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,default=7046)
    p.add_argument('--lr',type=float,default=.000008)
    run(p.parse_args())
