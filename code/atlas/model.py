"""Sparse residual policy for the frozen Passage DAPG actor, using public features only."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from horizon.policy import N,TOKEN,RollingActor,features,push

COUNT=64
WIDTH=2048
PARTS=8


def vector(x):
    # Give the image, task state and the action prior separate scales.
    return torch.cat([F.layer_norm(block,(block.size(-1),)) for block in
                      torch.split(x.float(),[320,256,TOKEN-576-2*N,2*N],dim=-1)],dim=-1)


def inputs(seq,thinned=False):
    cur=vector(seq[:,-1])
    # A second context view skips every other historical observation. In both
    # views the current action and the current observation stay identical.
    past=seq[:,1:-1:2] if thinned else seq[:,:-1]
    delta=cur-vector(past.float().mean(1))
    return torch.cat([cur,delta],-1)


def route(x,centers):
    key=F.normalize(x[:,:576],dim=-1)
    top=(key@centers.T).topk(2,dim=1)
    return top.indices,(top.values*12).softmax(-1)


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.up=nn.Linear(2*TOKEN,WIDTH)
        self.down=nn.Linear(WIDTH,N)
        self.drop=nn.Dropout(.2)
        nn.init.normal_(self.down.weight,std=.001)
        nn.init.zeros_(self.down.bias)

    def forward(self,x):
        raw=self.down(self.drop(F.gelu(self.up(x))))
        return 2.5*torch.tanh(raw/2.5)


class Atlas(nn.Module):
    def __init__(self,folder):
        super().__init__()
        self.experts=nn.ModuleList(Expert() for _ in range(COUNT))
        data=torch.load(Path(folder)/'router.pt',map_location='cpu',weights_only=True)
        self.register_buffer('centers',data['centers'])
        self.scale=float(data['scale'])
        for i in range(PARTS):
            states=torch.load(Path(folder)/f'atlas{i}.pt',map_location='cpu',weights_only=True)
            assert len(states)==COUNT//PARTS
            for j,sd in enumerate(states):
                self.experts[i*len(states)+j].load_state_dict(sd)

    def forward(self,seq):
        x=inputs(seq)
        ids,weight=route(x,self.centers)
        a,b=ids[0].tolist()
        delta=weight[0,0]*self.experts[a](x)+weight[0,1]*self.experts[b](x)
        return self.scale*delta,(a,b)


class AtlasActor(RollingActor):
    def __init__(self,folder):
        super().__init__(folder)
        self.atlas=Atlas(folder).eval()

    def reset(self):
        super().reset()
        self.expert_visits=[0]*COUNT
        self.reranked=self.resampled=self.accepted=0
        self.prev_logits=None

    @torch.inference_mode()
    def forward(self,obs):
        if obs['vec'].shape[0]!=1:
            raise ValueError('One live world at a time')
        tok=features(self.base,obs)
        seq=push(self.cache,tok[0]).unsqueeze(0)
        old,v=self.temporal(seq,self.strength)
        shift,ids=self.atlas(seq)
        for i in ids:
            self.expert_visits[i]+=1
        logits=(old+shift).masked_fill(~obs['mask'],-1e8)
        prior=tok[:,-N:].masked_fill(~obs['mask'],-1e8)
        self.calls+=1
        self.top=(int(prior.argmax(-1).item()),int(logits.argmax(-1).item()))
        self.changed+=int(self.top[0]!=self.top[1])
        self.reranked+=int(self.top[1]!=int(old.argmax(-1)))
        self.prev_logits=old
        self.shift+=float((logits.softmax(-1)-prior.softmax(-1)).abs().sum()*.5)
        return logits,v
