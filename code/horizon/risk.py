"""Estimate near-term locomotion hazards from a standard first-person image."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn


class RiskNet(nn.Module):
    """Conditional on continuing forward, predict air loss, descent and damage."""
    def __init__(self,temporal=False):
        super().__init__()
        self.temporal=temporal
        trunk=[]
        inc=6 if temporal else 3
        for depth,stride in ((24,2),(32,1),(48,2),(64,2),(80,2)):
            trunk.extend((nn.Conv2d(inc,depth,3,stride,1,bias=False),
                          nn.BatchNorm2d(depth),nn.SiLU()))
            inc=depth
        self.net=nn.Sequential(*trunk,nn.Flatten(),nn.Dropout(.20),
                               nn.Linear(80*3*3,96),nn.SiLU(),nn.Linear(96,3))

    def forward(self,x):
        f=x.float().permute(0,3,1,2)/127.5-1.
        if self.temporal:
            f=torch.cat([f[:,:3],f[:,:3]-f[:,3:]],dim=1)
        return self.net(f)


def reduce_view(rgb):
    """Match cv2 INTER_AREA for the integer 2x2 downsampling in training."""
    crop=rgb[24:120,16:112].astype(np.uint16)
    return ((crop[::2,::2]+crop[1::2,::2]+crop[::2,1::2]+crop[1::2,1::2]+2)//4).astype('uint8')


@lru_cache(maxsize=1)
def load_risk():
    path=Path(__file__).resolve().parents[1]/'weights'/'risk.pt'
    try:
        d=torch.load(path,map_location='cpu',weights_only=True)
    except TypeError:
        d=torch.load(path,map_location='cpu')
    with torch.random.fork_rng(devices=[]):
        model=RiskNet(d.get('temporal',False))
    model.load_state_dict(d['state'])
    return model.eval(),np.array(d['thresholds'],dtype=np.float32)


MOVES=frozenset(('forward','forward_jump','sprint_jump'))
ROAM=frozenset(('actor','wood','survey','travel','track','unstick','retreat'))


class RiskControl:
    """Limit risk overrides to daylight, above-ground movement toward the view."""
    def reset(self):
        super().reset()
        self.risk_views=self.risk_alerts=self.risk_brakes=self.risk_turns=0
        self._risk_until=-1
        self._risk_pending=False
        self._risk_last_turn=-300
        self._risk_view=None
        self.risk_evidence=None

    def _can_inspect(self,s):
        return (self.last_controller in ROAM and not self.sheltering
                and self.no_land_since is None and s['air']>=299
                and s['ticks']-self.last_water_tick>=65
                and s['ticks']>=self._risk_until and s['life']>0
                and abs(s['pitch'])<=33 and s['light']>=6)

    @torch.no_grad()
    def _hazard(self,observation,state,remaining=0):
        from mc_rl.features import pov_array
        x=reduce_view(pov_array(observation,128))
        model,thresholds=load_risk()
        if model.temporal:
            t,a,p=state['ticks']-remaining,state['yaw'],state['pitch']
            prev=x
            if self._risk_view is not None and self.pending in MOVES:
                old,heading,pitch,img=self._risk_view
                if 3<=t-old<=20 and abs((a-heading+180.)%360.-180.)<=30 and abs(p-pitch)<=12:
                    prev=img
            self._risk_view=(t,a,p,x)
            x=np.concatenate((x,prev),axis=-1)
        self.risk_views+=1
        p=model(torch.from_numpy(x[None])).sigmoid()[0].numpy()
        if (p>=thresholds).any():
            self.risk_alerts+=1
            self.risk_evidence={k:[float(v),float(t)] for k,v,t in zip(
                ('water','drop','hurt'),p,thresholds)}
            return True
        return False

    def should_interrupt(self,observation,state):
        if super().should_interrupt(observation,state):
            return True
        # Sample during execution too, after a preceding camera command.
        if (self.pending in MOVES and len(self.queue)%5==0 and self.queue
                and self.queue[0].get('forward') and self._can_inspect(state)
                and self._hazard(observation,state,len(self.queue))):
            self._risk_pending=True
            self.risk_brakes+=1
            return True
        return False

    def choose(self,observation,s):
        alert,self._risk_pending=self._risk_pending,False
        name=super().choose(observation,s)
        if name not in MOVES or not self._can_inspect(s):
            return name
        # The model is conditional on keeping heading. Never reject a route
        # because its planned initial turn looks away from the current view.
        for cmd in self.custom or ():
            if abs(cmd.get('camera',(0,0))[1])>30.:
                return name
            if cmd.get('forward'):
                break
        if not alert and not self._hazard(observation,s):
            return name
        from mc_rl.field_agent import camera
        t=s['ticks']
        self._risk_until=t+12
        self.risk_turns+=1
        # Turn further in the same direction to avoid repeated left/right flips.
        turn=119. if t-self._risk_last_turn>70 else 82.
        self._risk_last_turn=t
        steps=[{'sneak':1}]*3+[dict(camera(-s['pitch'],turn),sneak=1)]+[{'sneak':1}]*4
        return self._run('risk_avoid','turn_right_big',steps)
