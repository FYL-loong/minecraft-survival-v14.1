"""Short commitments and shelter preparation. No access to evaluation state."""
import math
import numpy as np
from mc_rl.agents import TURN_MACROS
from mc_rl.features import pov_array
from mc_rl.field_agent import camera
from mc_rl.macros import MACROS
from horizon.pickup import orange_pool
from prospect.hazards import hazard
from surface import angular_error,water_ahead


def bank_turn(rgb):
    r,g,b=rgb[73:111,25:89].astype('float32').transpose(2,0,1)
    water=(b>g*1.42)&(b>r*1.55)&(b>52)
    left,right=water[:,:32].mean(),water[:,32:].mean()
    if max(left,right)<.34:
        return 0.
    if min(left,right)>.22:
        return 156.
    return 64. if left>right else -64.


def adjust(s):
    # Work from fractional coordinates also for negative world positions.
    dx,dz=.5-s['x']%1.,.5-s['z']%1.
    if max(abs(dx),abs(dz))<.163:
        return []
    turn=angular_error(math.degrees(math.atan2(-dx,dz)),s['yaw'])
    count=min(5,max(2,round(math.hypot(dx,dz)/.075)))
    return ([dict(camera(25-s['pitch'],turn),sneak=1)]+[{'sneak':1,'forward':1}]*count
            +[{'sneak':1}]*5)


def conflicts(prev,move,aim_count,s,bearing,until):
    if (prev!='wood' or move not in TURN_MACROS or aim_count<2 or s['log'] or
            bearing is None or s['ticks']>=until):
        return False
    sign=1 if 'right' in move else -1
    return sign*angular_error(bearing,s['yaw']) < -14.


class Feedback:
    def reset(self):
        super().reset()
        self.aim_releases=self.exit_steps=self.wet_moves=self.dig_adjusts=0
        self.shelter_stops=self.carry_strides=0
        self.atlas_direct=0
        self._detour_at=self._water_time=-1000
        self._shore_step=False
        self._adjust_count=0
        self._last_window=None
        self._atlas_choice=None

    @property
    def atlas_changed(self):
        return self.model.reranked

    @property
    def atlas_sampled(self):
        return self.model.resampled

    @property
    def atlas_retained(self):
        return self.model.accepted

    @property
    def atlas_experts(self):
        return sum(x>0 for x in self.model.expert_visits)

    def plan(self,name,state,repeat):
        if self._atlas_choice is not None and MACROS[self._atlas_choice]==name:
            self.model.accepted+=1
            if self.custom is None and self.last_controller in ('actor','survey','recipe'):
                self.atlas_direct+=1
        self._atlas_choice=None
        return super().plan(name,state,repeat)

    def _carry(self,s):
        name=super()._carry(s)
        # Keep the parent turn and avoid extending the distance moved between
        # visual safety checks. Only shorten idle gaps on dry flat ground.
        if (self.last_controller=='travel' and name=='sprint_jump' and s['life']>=17
                and s['air']>=299 and s['light']>=10 and abs(s['y']-round(s['y']))<.035
                and s['stuck']<2 and self.custom and len(self.custom)==15):
            self.carry_strides+=1
            self.custom=self.custom[:1]+self.custom[2:-1]
        return name

    def choose(self,observation,s):
        prev=self.last_controller
        t=s['ticks']
        if prev=='water' or s['air']<299:
            self._water_time=t
        if conflicts(prev,self.pending,self.focus.aim_count,s,self.bearing,self.until):
            self.until=0
            self.bearing=None
            self.next_leg=max(self.next_leg,t+36)
            self.aim_releases+=1
        detours=self.detours
        last_detour=self._detour_at
        self._detour_at=-1000
        answer=super().choose(observation,s)
        if self.detours>detours and answer in TURN_MACROS:
            self._detour_at=t
        if (t<=950 and t-last_detour==4 and prev=='actor' and self.pending in TURN_MACROS
                and self.last_controller=='actor' and answer in TURN_MACROS and not s['log']
                and not self.focus.holding and not self.focus.aim_count
                and s['life']>=17 and s['air']>=299 and s['light']>=10 and not self.sheltering
                and t-self._water_time>64 and self.no_land_since is None
                and abs(s['pitch'])<25 and abs(s['y']-round(s['y']))<.04):
            rgb=pov_array(observation,128)
            if not (water_ahead(rgb) or hazard(rgb) or orange_pool(rgb)):
                self.exit_steps+=1
                return self._run('actor','forward',[{'sneak':1,'forward':1}]*7+[{'sneak':1}]*2)
        return answer

    def _ore_probe(self,s,side,upper,exploratory=False):
        if exploratory:
            self._last_window=round(s['y'])
        return super()._ore_probe(s,side,upper,exploratory)

    def _shaft(self,rgb,s):
        name=super()._shaft(rgb,s)
        if self.last_controller!='shelter' or name!='dig_down':
            return name
        m=self.skill_mem
        stable=(s['air']>=299 and abs(s['y']-round(s['y']))<.045 and s['life']>=13)
        if (not m.dig_anchor and stable and s['ticks']-self._water_time<600 and self.wet_moves<3
                and s['ticks']<11000 and s['light']>=9 and not orange_pool(rgb) and not hazard(rgb)):
            turn=bank_turn(rgb)
            if turn:
                self.wet_moves+=1
                self._shore_step=True
                return self._run('inland','sneak',[dict(camera(16.-s['pitch'],turn),sneak=1)]
                                 +[{'sneak':1}]*4)
            if self._shore_step:
                self._shore_step=False
                self.wet_moves+=1
                return self._run('inland','forward',[{'forward':1,'sneak':1}]*10+[{'sneak':1}]*4)
        if stable and m.shaft_depth<2 and self._adjust_count<2:
            steps=adjust(s)
            if steps:
                self._adjust_count+=1
                self.dig_adjusts+=1
                return self._run('settle','sneak',steps)
        self.custom=[camera(89.5-s['pitch'],0.),{},{}]+[{'attack':1}]*64+[{}]*8
        return name

    def should_interrupt(self,observation,state):
        if super().should_interrupt(observation,state):
            return True
        if (self.last_controller=='shelter' and self.pending=='dig_down' and self.prev_state
                and self.prev_state['y']-state['y']>.065 and self.queue
                and self.queue[0].get('attack')):
            self.mem.ticks+=14-len(self.queue)
            self.queue=[{}]*14
            self._adjust_count=0
            self.shelter_stops+=1
        return False
