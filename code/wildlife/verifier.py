"""Three-class classifier with local and whole-crop features."""
import torch
from torch import nn

class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        blocks=[]
        widths=[3,24,32,48,64,80,96,112]
        for c,d,stride in zip(widths,widths[1:],[2,1,2,1,2,1,2]):
            blocks.extend([nn.Conv2d(c,d,3,stride,1,bias=False),nn.BatchNorm2d(d),nn.SiLU()])
        self.encoder=nn.Sequential(*blocks)
        self.pool=nn.AvgPool2d(2)
        self.head=nn.Sequential(nn.Dropout(.12),nn.Linear(112*5,3))
    def forward(self,x):
        z=self.encoder(x)
        center=z[:,:,1:3,1:3].mean((2,3))
        return self.head(torch.cat([self.pool(z).flatten(1),center],1))
