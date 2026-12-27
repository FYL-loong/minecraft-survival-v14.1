"""Stride-4 visual heatmap and metric range from the gameplay frame."""
import torch
from torch import nn


def conv(a,b,s=1,d=1):
    return nn.Sequential(nn.Conv2d(a,b,3,s,d,dilation=d,bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.net = nn.Sequential(conv(width,width,d=dilation),
                                 nn.Conv2d(width,width,3,padding=1,bias=False),
                                 nn.BatchNorm2d(width))
        self.act = nn.SiLU()

    def forward(self,x):
        return self.act(x+self.net(x))


class PursuitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(conv(3,24,2),conv(24,32),conv(32,48,2),
                                      Residual(48,1),Residual(48,2),Residual(48,3),
                                      conv(48,48))
        self.readout = nn.Conv2d(48,2,1)
        nn.init.constant_(self.readout.bias[0], -4.)
        nn.init.constant_(self.readout.bias[1], 1.5)

    def forward(self,x):
        return self.readout(self.features(x))
