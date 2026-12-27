"""RGB-only pursuit. Teacher data and privileged observations are not loaded."""
from functools import lru_cache
from pathlib import Path
import math

import numpy as np
import torch
from hunt.pursuit import Pursuit as Locator
from .verifier import Verifier


@lru_cache(maxsize=1)
def load_verifier():
    payload=torch.load(Path(__file__).with_name('verify.pt'),map_location='cpu',weights_only=True)
    net=Verifier().eval()
    net.load_state_dict(payload['model'])
    return net


class Pursuit(Locator):
    def __init__(self):
        super().__init__()
        self.verifier=load_verifier()
        self.gate=.75
        self.swing_gate=.80
        self.wolf_limit=.015
        self.stable=self.recent_hits=0
        self.blocked_wolves=self.rejected=0
        self.last_scores=(0.,0.)
        self.last_risk=-1000
        self.recent_veto=-1000
        self.uncertain_steps=0

    @torch.inference_mode()
    def verify(self,rgb,u,v):
        pad=np.pad(np.asarray(rgb,dtype=np.uint8),((32,32),(32,32),(0,0)),mode='edge')
        x,y=int(round(u)),int(round(v))
        pair=np.stack((pad[y:y+64,x:x+64],pad[64:128,64:128]))
        patch=torch.from_numpy(pair).permute(0,3,1,2).float()/127.5-1
        return self.verifier(patch).softmax(1).numpy()

    def act(self,rgb128,state):
        tick=int(state['ticks'])
        if tick<self.cooldown or state.get('meat',0) or state.get('air',300)<285:
            return None
        tracking=tick-self.last_seen<=15
        score,u,v,d=self.detect(rgb128,tracking)
        self.last_score,self.last_distance=round(score,3),round(d,2)
        proposal,center=self.verify(rgb128,u,v)
        self.last_scores=(round(float(proposal[1]),3),round(float(center[1]),3))
        risk=max(proposal[2],center[2])
        if risk>=self.wolf_limit:
            self.last_risk=tick
        if risk>=.10:
            self.cooldown=tick+42
            self.blocked_wolves+=1
            self.recent_veto=tick
            self.last_strike=self.last_seen=-1000
            self.stable=self.uncertain_steps=0
            return None
        # A close animal may fill the whole view and cease to form a sharp
        # local peak. Only use this shortcut with a clean crosshair crop.
        if center[1]>=.95 and risk<self.wolf_limit and (proposal[1]<self.gate or score<.27):
            u,v=63.5,63.5
            d=min(d,3.05)
            score=max(.54,score)
            proposal=center
        yaw=math.degrees(math.atan2(u-63.5,91.4))
        pitch=math.degrees(math.atan2(v-63.5,91.4))
        pitch=min(72.-state['pitch'],max(-35.-state['pitch'],pitch))
        good=(score>=(.19 if tracking else .29) and proposal[1]>=self.gate)
        if not good:
            self.rejected+=1
            self.stable=0
            if tick-self.last_strike<16 and tracking and tick-self.last_risk>12:
                # Follow the last good bearing briefly to pick up drops.
                return 'forward',[{'forward':1} for _ in range(4)]
            if d>3.4 and score>.57 and proposal[1]>.27 and risk<.04:
                self.uncertain_steps+=1
                if self.uncertain_steps<=3:
                    return 'forward',[{'camera':np.array([pitch*.5,yaw*.8],np.float32)}]+[{'forward':1} for _ in range(4)]
                self.cooldown=tick+28
            self.uncertain_steps=0
            return None

        heading=state['yaw']+yaw
        if not tracking:
            self.track_start=tick
            self.position=state['x'],state['z']
            self.repeats=self.recent_hits=0
        if tick-self.track_start>170 or self.repeats>=12 or self.recent_hits>=6:
            self.cooldown=tick+46
            return None
        self.uncertain_steps=0
        aligned=tracking and abs((heading-self.heading+180)%360-180)<25
        self.stable=self.stable+1 if aligned else 1
        moved=math.hypot(state['x']-self.position[0],state['z']-self.position[1])
        self.position=state['x'],state['z']
        self.repeats=self.repeats+1 if moved<.16 else 0
        self.heading=heading
        self.sightings+=1
        self.last_seen=tick
        # Any recent wolf suspicion blocks an attack even if the latest crop
        # is momentarily occluded. Both target and actual crosshair must agree.
        strike=(self.stable>=2 and d<3.50 and tick-self.last_strike>=13 and
                tick-self.last_risk>12 and tick-self.recent_veto>58 and
                math.hypot(yaw,pitch)<14 and center[1]>=self.swing_gate and
                proposal[1]>=self.swing_gate and risk<self.wolf_limit)
        if strike:
            self.last_strike=tick
            self.strikes+=1
            self.recent_hits+=1
        commands=[]
        for t in range(4 if d<4.4 else 6):
            cmd={}
            if t<2:
                cmd['camera']=np.asarray([pitch*.46,yaw*.48],np.float32)
            if strike and t==2:cmd['attack']=1
            # Avoid running through nearby animals before the camera settles.
            if d>3.3 or (2.45<d<=3.3 and t>=2) or (strike and t==3):
                cmd['forward']=1
                if d>5.5 and abs(yaw)<14:cmd['sprint']=1
                if self.repeats>=2 and d>3:cmd['jump']=1
            commands.append(cmd)
        return ('attack' if strike else 'forward'),commands
