"""Frozen DAPG features and an eight-decision temporal actor-critic."""
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F

from mc_rl.macros import NUM_MACROS as N
from mc_rl.skill_model import TOTAL_VEC_DIM, load_skill_checkpoint

WINDOW=8
TOKEN=320+256+TOTAL_VEC_DIM+2*N
WIDTH=640


@torch.no_grad()
def features(base, obs):
    h,vis=base.encode(obs)
    mask=obs['mask']
    scores=base.logits_from_features(h,mask).float().log_softmax(-1)
    # Illegal actions are stored separately from the finite token, including in half precision.
    scores=scores.masked_fill(~mask,0.)
    vec=obs['vec'].float().clone()
    vec[:,-8:]/=N
    return torch.cat((h,vis,vec,mask.float(),scores),dim=-1)


def history(tokens, lower, ids, length=WINDOW):
    # Left padding repeats the first available observation, never another world.
    steps=torch.arange(1-length,1,device=ids.device)
    return tokens[torch.maximum(ids[:,None]+steps,lower[ids,None])]


def push(cache, current, update=True):
    rows=list(cache)[1-WINDOW:]+[current]
    if update:
        cache.append(current)
    return torch.stack([rows[0]]*(WINDOW-len(rows))+rows)


class Block(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width)
        self.out=nn.Linear(width,width)
        self.mlp=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4*width),nn.GELU(),
                               nn.Linear(4*width,width))

    def forward(self,x):
        b,t,w=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(b,t,3,8,w//8).permute(2,0,3,1,4).unbind(0)
        mixed=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(mixed.transpose(1,2).reshape(b,t,w))
        return x+self.mlp(x)


class Temporal(nn.Module):
    def __init__(self,width=WIDTH,depth=4):
        super().__init__()
        self.width=width
        self.depth=depth
        self.input=nn.Sequential(nn.LayerNorm(TOKEN),nn.Linear(TOKEN,width))
        self.pos=nn.Parameter(torch.randn(1,WINDOW,width)*.04)
        self.blocks=nn.Sequential(*(Block(width) for _ in range(depth)),nn.LayerNorm(width))
        self.heads=nn.ModuleList(nn.Sequential(nn.Linear(width,256),nn.SiLU(),
                                              nn.Linear(256,N)) for i in range(3))
        self.router=nn.Linear(width,3)
        self.critic=nn.Sequential(nn.Linear(width,256),nn.SiLU(),nn.Linear(256,1))
        for head in self.heads:
            nn.init.zeros_(head[-1].bias)
            nn.init.normal_(head[-1].weight,std=.002)

    def forward(self,seq,strength=1.0):
        # Corrections to the pretrained log probabilities have a bounded magnitude.
        seq=seq.float()
        mask=seq[:,-1,-2*N:-N]>.5
        old=seq[:,-1,-N:]
        x=self.blocks(self.input(seq)+self.pos)[:,-1]
        weights=self.router(x).float().softmax(-1)
        change=(torch.stack([m(x) for m in self.heads],1).float()*weights.unsqueeze(-1)).sum(1)
        logits=(old+strength*2.25*(change/2.25).tanh()).masked_fill(~mask,-1e8)
        return logits,self.critic(x).float().flatten()


def save(net,path,stage):
    # One portable, CPU-loadable fp16 state, shared frozen encoder stored separately.
    torch.save(dict(version=1,width=net.width,depth=net.depth,stage=stage,
                    state={k:v.detach().half().cpu() for k,v in net.state_dict().items()}),path)


def restore(path,device='cpu'):
    payload=torch.load(str(path),map_location='cpu',weights_only=True)
    if payload['version']!=1:
        raise ValueError('Unsupported temporal weights')
    net=Temporal(payload['width'],payload['depth'])
    net.load_state_dict(payload['state'])
    return net.to(device).eval()


class RollingActor(nn.Module):
    """Called by the original action sampler after its legality and task checks."""
    pov_size=128
    def __init__(self,folder,strength=1.):
        super().__init__()
        self.base=load_skill_checkpoint(folder/'expedition.pt',device='cpu')[0].eval()
        self.temporal=restore(folder/'temporal.pt')
        self.cache=deque(maxlen=WINDOW-1)
        self.strength=strength
        self.reset()

    def reset(self):
        self.cache.clear()
        self.calls=self.changed=0
        self.shift=0.
        self.top=None

    @torch.inference_mode()
    def forward(self,obs):
        if obs['vec'].shape[0]!=1:
            raise ValueError('One live world per actor')
        tok=features(self.base,obs)
        seq=push(self.cache,tok[0]).unsqueeze(0)
        logits,v=self.temporal(seq,self.strength)
        prior=tok[:,-N:].masked_fill(~obs['mask'],-1e8)
        self.calls+=1
        self.top=(int(prior.argmax(-1).item()),int(logits.argmax(-1).item()))
        self.changed+=int(self.top[0]!=self.top[1])
        self.shift+=float((logits.softmax(-1)-prior.softmax(-1)).abs().sum()*.5)
        return logits,v
