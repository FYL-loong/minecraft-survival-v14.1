"""Opt-in changes after the locked 12-world comparison."""
import numpy as np

from mc_rl.features import pov_array
from mc_rl.field_agent import camera
from prospect.hazards import FIELD,WALK


def follow(steps):
    if len(steps)!=64 or sum(bool(a.get('attack')) for a in steps)!=49:
        raise ValueError('Unexpected ore primitive')
    return (steps[:3]+[{}]*5+[{'attack':1}]*56+[{}]*16
            +[{'forward':1,'sneak':1}]*5+[{'sneak':1}]*8)


def orange_pool(rgb):
    """Large luminous orange floor patches, excluding sparks, sky and distant flecks."""
    if rgb.shape!=(128,128,3):
        return False
    r,g,b=rgb[62:117,22:106].astype(np.int16).transpose(2,0,1)
    hot=(r>165)&(g>43)&(g<186)&(r*10>g*14)&(b<45)&(g>2*b)
    return bool(hot.sum()>=108 and hot[:,14:-14].sum()>=44 and hot[18:].sum()>=34
                and (hot.sum(0)>=5).sum()>=6)


class FollowUp:
    def reset(self):
        super().reset()
        self.lava_stops=self.long_probes=0
        self._lava=False

    def _ore_probe(self,s,side,upper,exploratory=False):
        count=self.mineral_targets
        name=super()._ore_probe(s,side,upper,exploratory)
        if self.mineral_targets>count and self.last_controller=='wall':
            self.custom=follow(self.custom)
            self.long_probes+=1
        return name

    def should_interrupt(self,observation,state):
        if super().should_interrupt(observation,state):
            return True
        if (self.last_controller in FIELD and self.pending in WALK and not self.sheltering
                and self.queue and len(self.queue)%2==0 and self.queue[0].get('forward')
                and orange_pool(pov_array(observation,128))):
            self._lava=True
            return True
        return False

    def choose(self,observation,s):
        alarm,self._lava=self._lava,False
        name=super().choose(observation,s)
        if (s['alive'] and s['life']>0 and self.last_controller in FIELD and not self.sheltering
                and (alarm or (name in WALK and orange_pool(pov_array(observation,128))))):
            self.lava_stops+=1
            self._escape_mode=None
            return self._run('lava_avoid','back',[{'sneak':1,'back':1}]*5+
                             [dict(camera(12.-s['pitch'],137.),sneak=1)]+[{'sneak':1}]*4)
        return name
