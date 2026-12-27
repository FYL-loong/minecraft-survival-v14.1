"""External recorder only. Capture the input and two later observations without stepping the world."""
import json
from pathlib import Path
import numpy as np
from mc_rl.features import snapshot,pov_array
from mc_rl.macros import MACROS


class Witness:
    def __init__(self):
        self.calls=0
        self.macros=0
        self.events={}
        self.pending=[]

    @staticmethod
    def point(raw,t):
        s=snapshot(raw)
        return (dict(t=int(t),hp=round(s['life'],2),air=int(s['air']),food=int(s['food']),
                     coal=int(s['coal']),torch=int(s['torch']),log=int(s['log']),
                     x=round(s['x'],2),y=round(s['y'],2),z=round(s['z'],2)),
                pov_array(raw,128).copy())

    def observe(self,agent,raw,tick):
        for e in self.pending[:]:
            # Targets are 16 and 80 ticks after the initial decision.
            if tick>=e['tick']+(16 if len(e['points'])==1 else 80):
                e['points'].append(self.point(raw,tick))
                if len(e['points'])==3:
                    self.pending.remove(e)
        if len(agent.macros)==self.macros:
            return
        self.macros=len(agent.macros)
        ctrl=agent.last_controller
        name=agent.pending
        current=agent.temporal_calls
        if current>self.calls:
            self.calls=current
            a,b=agent.model.top
            if (a!=b and name==MACROS[b] and ctrl in ('survey','actor')):
                self.begin('policy',ctrl,name,tick,raw,prior=MACROS[a],top=MACROS[b])
        if ctrl=='risk_avoid':
            self.begin('risk',ctrl,name,tick,raw,forecast=agent.risk_evidence)
        if ctrl=='escape' and agent.aid_views>0:
            self.begin('aid',ctrl,name,tick,raw)
        if ctrl=='wall' and agent.mineral_targets>getattr(self,'mineral',0):
            self.mineral=agent.mineral_targets
            self.begin('mineral',ctrl,name,tick,raw)
        if name=='place_torch':
            self.begin('lamp',ctrl,name,tick,raw)

    def begin(self,key,ctrl,name,t,raw,**labels):
        if key in self.events:
            return
        event=dict(goal=ctrl,action=name,tick=t,points=[self.point(raw,t)],**labels)
        self.events[key]=event
        self.pending.append(event)

    def write(self,folder,seed,raw,tick):
        images=[]
        events={}
        for k,e in self.events.items():
            rows=[]
            for state,image in e['points']:
                rows.append(dict(state,index=len(images)))
                images.append(image)
            if len(rows)<3 and tick>rows[-1]['t']:
                state,image=self.point(raw,tick)
                rows.append(dict(state,index=len(images)))
                images.append(image)
            events[k]=dict(e,points=rows)
        p=Path(folder)/'witness'
        p.mkdir(exist_ok=True)
        np.savez_compressed(p/('seed_%d.npz'%seed),frames=np.asarray(images,dtype=np.uint8),
                            meta=json.dumps(dict(seed=seed,events=events)))
