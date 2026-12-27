"""Feedback for walking, reaching and digging. Public observations at repeat=1."""
import math
from collections import deque
import numpy as np

from mc_rl.agents import TURN_MACROS
from mc_rl.features import pov_array
from mc_rl.field_agent import camera
from prospect.hazards import WALK,hazard
from horizon.pickup import orange_pool
from surface import angular_error,water_ahead
from timber.focus import ReachFocus
from .net import estimate,shrink


class Commit(ReachFocus):
    def act(self,rgb,s,proposal):
        gained=s['log']>self.last_log
        holds,stamp=self.holds,self.strike_tick
        if gained or t_since(self,s)>36:
            self.last_align=self.reversals=0
        advances=0 if gained else self.advances
        answer=super().act(rgb,s,proposal)
        if self.advances>advances and self.strike_tick==s['ticks']:
            # A far target changed the proposed swing into a walk. No attack was issued.
            self.holds,self.strike_tick=(0,-10000) if gained else (holds,stamp)
        # Approach with the original damping. Increase the correction only for
        # repeated turns to the same side of the same candidate.
        if (answer and self.aim_count>=2 and answer[0] in TURN_MACROS and not self.reversals
                and t_since(self,s)<32 and 'camera' in answer[1][0]):
            view=answer[1][0]['camera']
            view[1]=np.clip(view[1]*1.5,-25.,25.)
        if answer and answer[0] in TURN_MACROS:
            self.adjusted=s['ticks']
        return answer


def t_since(focus,s):
    return s['ticks']-getattr(focus,'adjusted',-1000)


def distance(s,point):
    return math.hypot(s['x']-point[0],s['z']-point[1])


def center(s):
    dx,dz=.5-s['x']%1,.5-s['z']%1
    if max(abs(dx),abs(dz))<=.184:
        return []
    yaw=angular_error(math.degrees(math.atan2(-dx,dz)),s['yaw'])
    # Stay on the supporting block. Wait for motion to decay before aiming down.
    ticks=3 if math.hypot(dx,dz)<.32 else 5
    return [dict(camera(0.,yaw),sneak=1)]+[{'sneak':1,'forward':1}]*ticks+[{'sneak':1}]*5


class Skills:
    def reset(self):
        super().reset()
        self.focus=Commit()
        self.recent=deque()
        self.visits={}
        self.fails=deque(maxlen=10)
        self.bearing=self.last_view=self.last_view_state=None
        self.until=self.next_exit=self.next_leg=0
        self.search_legs=self.detours=self.pass_views=self.step_ups=0
        self.center_moves=self.rock_holds=self.floor_stops=self.saved_attacks=0
        self.pickup_stops=0
        self.crossing=None
        self.crossings=self.returns=0
        self.next_crossing=2400

    def _shaft(self,rgb,s):
        name=super()._shaft(rgb,s)
        if (name=='dig_down' and self.last_controller=='mine' and self.stalled>=1
                and s['sealed'] and s['air']>=299 and s['hand']=='wooden_pickaxe'
                and abs(s['y']-round(s['y']))<.04 and s['sky']<.5):
            steps=center(s)
            if steps:
                self.center_moves+=1
            # An intact but resistant floor needs one uninterrupted attempt.
            strong=self.stalled>=2 or not steps
            self.rock_holds+=int(strong)
            self.custom=(steps+[camera(89.5-s['pitch'],0.),{},{}]+
                         [{'attack':1}]*(161 if strong else 56)+[{}]*12)
        return name

    def should_interrupt(self,observation,state):
        if super().should_interrupt(observation,state):
            return True
        if self.crossing is not None and self.last_controller=='water' and self.queue:
            if (state['air']<235 or state['life']<self.prev_state['life']-.5 or
                    (len(self.queue)%3==0 and orange_pool(pov_array(observation,128)))):
                self.crossing=None
                return True
        if (self.pending=='chop' and self.last_controller in ('wood','actor')
                and self.prev_state and state['log']>self.prev_state['log']
                and 5<len(self.queue)<=23 and self.queue[0].get('attack')):
            self.pickup_stops+=1
            self.mem.ticks+=3-len(self.queue)
            self.queue=[{}]*3
        if (self.pending=='dig_down' and self.last_controller=='mine' and self.prev_state
                and self.prev_state['y']-state['y']>.065 and self.queue
                and self.queue[0].get('attack')):
            self.floor_stops+=1
            self.saved_attacks+=sum(bool(a.get('attack')) for a in self.queue)
            # The agent pre-charged the complete queue. Keep an observable settling
            # interval so the next mineral scan sees the newly exposed layer.
            self.mem.ticks+=14-len(self.queue)
            self.queue=[{}]*14
        return False

    def _direction(self,s,blocked):
        def cost(turn):
            angle=s['yaw']+turn
            a=math.radians(angle)
            value=abs(turn)/150
            for d in (3,6,10,14,19,24):
                cell=(math.floor((s['x']-math.sin(a)*d)/4),math.floor((s['z']+math.cos(a)*d)/4))
                age=s['ticks']-self.visits.get(cell,-10000)
                value+=max(0.,2-age/1400.)
            for x,z,yaw,t in self.fails:
                if distance(s,(x,z))<5 and s['ticks']-t<200 and abs(angular_error(yaw,angle))<47:
                    value+=8
            return value
        candidates=[77,-77,124,-124,174] if blocked else [0,41,-41,82,-82,130,-130,176]
        return s['yaw']+min(candidates,key=cost)

    def _coast(self,s,rgb):
        # Only allow an open-water search after extensive fruitless coastal travel.
        if self.crossing is None:
            if not (self.next_crossing<=s['ticks']<6100 and s['life']>=19 and s['food']>=17
                    and s['air']>=299 and abs(s['pitch'])<19 and abs(s['y']-round(s['y']))<.04
                    and self.search_legs>=3 and water_ahead(rgb) and s['sky'] and s['light']>=10):
                return
            r,g,b=rgb[59:83,10:118].astype(float).transpose(2,0,1)
            if ((b>1.4*g)&(b>1.5*r)&(b>65)).mean()<.43:
                return
            self.crossing=(s['x'],s['z'],s['ticks'],s['yaw'])
            self.swim_progress=self.crossing[:3]
            self.crossings+=1
            self.next_crossing=s['ticks']+2550
        x,z,t,yaw=self.crossing
        age=s['ticks']-t
        if distance(s,self.swim_progress)>1.5:
            self.swim_progress=(s['x'],s['z'],s['ticks'])
        dry=s['air']>=299 and abs(s['y']-round(s['y']))<.035
        if (s['life']<16 or s['food']<10 or s['air']<235 or age>=2380 or s['ticks']>9000
                or s['ticks']-self.swim_progress[2]>65 or (dry and age>=45 and not water_ahead(rgb))
                or (age>90 and distance(s,(x,z))<2) or orange_pool(rgb) or hazard(rgb)):
            self.crossing=None
            return
        if age>=940:
            self.returns+=1
            turn=self._heading(s,(x,z))
        else:
            turn=angular_error(yaw,s['yaw'])
        return self._run('water','forward_jump',[dict(camera(-5-s['pitch'],turn),jump=1)]+
                         [{'forward':1,'jump':1}]*9)

    def choose(self,observation,s):
        p=self.prev_state
        t=s['ticks']
        previous=self.last_controller
        if previous in ('risk_avoid','ravine_avoid','cactus_avoid','lava_avoid','avoid','escape','flee'):
            self.crossing=self.bearing=None
            self.until=0
            self.next_leg=max(self.next_leg,t+90)
            self.next_exit=max(self.next_exit,t+20)
            if p:
                self.fails.append((p['x'],p['z'],p['yaw'],t))
        failed=(p is not None and previous in ('actor','wood','survey','travel','retreat','unstick')
                and self.pending in WALK and t-p['ticks']>=6 and distance(s,(p['x'],p['z']))<.19)
        if failed:
            self.fails.append((s['x'],s['z'],s['yaw'],t))
        name=super().choose(observation,s)
        c=self.last_controller
        if (self.sheltering or t>=10400 or s['life']<13 or s['food']<=6
                or (p and p['life']>s['life']+.5)):
            self.crossing=None
            return name
        self.visits[(math.floor(s['x']/4),math.floor(s['z']/4))]=t
        self.recent.append((s['x'],s['z'],t,failed))
        while self.recent and t-self.recent[0][2]>140:
            self.recent.popleft()
        seeking=(s['log']==0 and not s['planks'] and not s['wooden_pickaxe'] and not s['wooden_sword']
                 and not self.focus.holding and not self.focus.aim_count and t-self.focus.strike_tick>120)
        if self.crossing is not None:
            if (seeking and c in ('water','actor','wood','unstick')
                    and not any('place' in a for a in self.custom or ())
                    and (c=='water' or name in WALK or name in TURN_MACROS)):
                answer=self._coast(s,pov_array(observation,128))
                if answer:
                    return answer
            self.crossing=None
        if (c not in ('actor','survey','travel','wood','unstick') or self.no_land_since is not None
                or s['air']<299 or t-self.last_water_tick<70 or s['light']<7 or s['meat']
                or (name not in WALK and name not in TURN_MACROS and name not in ('look_up','look_down','look_level'))
                or (c=='wood' and (not seeking or self.focus.advances>0)) or self.focus.holding
                or (p and p['y']-s['y']>.5)):
            return name
        rgb=pov_array(observation,128)
        if seeking and c in ('actor','wood','unstick'):
            coastal=self._coast(s,rgb)
            if coastal:
                return coastal
        current=shrink(rgb)
        old,prev=self.last_view_state,self.last_view
        self.last_view_state,self.last_view=s,current
        stuck=(t-self.recent[0][2]>=90 and sum(r[3] for r in self.recent)>=2
               and max(distance(s,r) for r in self.recent)<1.5)
        search=seeking and t>950 and c in ('actor','wood','unstick')
        if (not (stuck or failed or search) or water_ahead(rgb) or abs(s['pitch'])>40
                or abs(s['y']-round(s['y']))>.045):
            return name
        self.pass_views+=1
        walk,jump=estimate(old,s,prev,current)
        if t>=self.next_exit and (stuck or (failed and jump>=.55)):
            self.detours+=1
            self.next_exit=t+34
            self.bearing=self._direction(s,True)
            self.until=t+32
            return self._run(c,'turn_right_big' if angular_error(self.bearing,s['yaw'])>0 else 'turn_left_big',
                 [dict(camera(9.-s['pitch'],angular_error(self.bearing,s['yaw'])),sneak=1)]+[{'sneak':1}]*3)
        if (failed or (search and walk>.55)) and jump<.45 and t>=self.next_exit:
            self.step_ups+=1
            self.next_exit=t+18
            return self._run(c,'forward_jump',[{'forward':1,'jump':1}]*7+[{'sneak':1}]*5)
        if not search:
            return name
        if t>=self.next_leg and t>=self.until:
            self.bearing=self._direction(s,False)
            self.until=t+220
            self.next_leg=t+275
            self.search_legs+=1
        if t<self.until:
            turn=angular_error(self.bearing,s['yaw'])
            if abs(turn)>28:
                return self._run('actor','turn_right_big' if turn>0 else 'turn_left_big',
                                 [dict(camera(8-s['pitch'],turn),sneak=1)]+[{'sneak':1}]*3)
            return self._run('actor','forward',[camera(8-s['pitch'],turn)]+
                             [{'forward':1}]*8+[{'sneak':1}]*3)
        return name
