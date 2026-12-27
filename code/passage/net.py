"""Estimate horizontal blockage for one eight-tick walk or jump from two observations."""
from functools import lru_cache
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn


def shrink(rgb):
    return rgb.reshape(64,2,64,2,3).mean((1,3)).astype('uint8')


def inputs(old,s,prev,current):
    valid=(old is not None and 4<=s['ticks']-old['ticks']<=16 and
           abs((s['yaw']-old['yaw']+180)%360-180)<12 and abs(s['pitch']-old['pitch'])<8)
    velocity=height=0.
    if valid:
        dt=s['ticks']-old['ticks']
        velocity=min(1.,math.hypot(s['x']-old['x'],s['z']-old['z'])*4/dt)
        height=np.clip((s['y']-old['y'])*8/dt,-1.,1.)
    return np.concatenate([current,prev if valid else current],2),[s['pitch']/40.,velocity,height,float(valid)]


class PassageNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        ch=6
        for width in (32,64,96,160):
            for stride in (2,1):
                layers.extend([nn.Conv2d(ch,width,3,stride,1,bias=False),nn.BatchNorm2d(width),nn.SiLU()])
                ch=width
        self.encoder=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(4*4*160+4,256),nn.SiLU(),nn.Dropout(.25),nn.Linear(256,2))

    def forward(self,x,state):
        h=self.encoder(x.permute(0,3,1,2).float()/127.5-1.)
        return self.head(torch.cat([h.flatten(1),state],1))


@lru_cache(maxsize=1)
def load():
    model=PassageNet()
    model.load_state_dict(torch.load(Path(__file__).resolve().parents[1]/'weights/pass.pt',
                                     weights_only=True,map_location='cpu'))
    return model.eval()


@torch.inference_mode()
def estimate(old,s,prev,current):
    image,state=inputs(old,s,prev,current)
    return load()(torch.from_numpy(image[None]),torch.tensor([state],dtype=torch.float32)).sigmoid()[0].tolist()
