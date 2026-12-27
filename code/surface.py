"""Short movement commitments, recovery and meals from standard observations."""
import math
import numpy as np

from mc_rl.field_agent import camera
from mc_rl.features import pov_array
from mc_rl.agents import TURN_MACROS
from timber.focus import ReachFocus


def water_ahead(rgb):
    """Exclude the upper sky, hotbar and most of the hand."""
    r,g,b = rgb[73:111,25:88].astype('float32').transpose(2,0,1)
    return float(((b>g*1.42)&(b>r*1.55)&(b>52)).mean()) > .27


def angular_error(target,current):
    return (target-current+180.)%360.-180.


class Surface:
    def reset(self):
        super().reset()
        self.focus = ReachFocus()
        self.shore_heading = self.last_ground = self.lunch_area = None
        self.next_retreat = self.next_water_turn = self.next_escape = 0
        self.loop_turns = self.scouts = self.wet_steps = 0
        self.no_land_since = None
        self.banks_avoided = 0
        self.dry_steps = 0
        self.track_origin = None
        self.stale_tracks = 0

    def _heading(self,s,target):
        dx,dz = target[0]-s['x'],target[1]-s['z']
        return angular_error(math.degrees(math.atan2(-dx,dz)),s['yaw'])

    def _stop_and_turn(self,s,angle):
        return self._run('avoid','turn_right_big' if angle>0 else 'turn_left_big',
                         [dict(camera(-s['pitch'],angle),sneak=1)]+[{'sneak':1}]*5)

    def _swim(self,s,old):
        t=s['ticks']
        # Return to an observed landing location instead of changing heading
        # each time the head bobs above the water.
        if self.no_land_since is None:
            self.no_land_since=t
            self.shore_heading=None
            self.wet_steps=0
        grounded=s['air']>=299 and abs(s['y']-round(s['y']))<.035
        self.dry_steps=self.dry_steps+1 if grounded else 0
        if self.dry_steps>=2:
            # The parent remembers the water for 65 ticks after surfacing.
            # Don't keep jumping into the next hole when already on land.
            self.last_water_tick=-500
            self.no_land_since=self.shore_heading=None
            self.dry_steps=0
            return self._run('brace','sneak',[{'sneak':1}]*6)
        self.wet_steps+=1
        self.sheltering=False
        if self.last_controller=='water' and self.custom and any('place' in a for a in self.custom):
            return old
        if self.shore_heading is None:
            turn=0.
            if self.last_ground and math.hypot(s['x']-self.last_ground[0],s['z']-self.last_ground[1])>1.1:
                turn=self._heading(s,self.last_ground)
            self.shore_heading=s['yaw']+turn
        if self.wet_steps%21==0 or (self.wet_steps>=5 and s['stuck']>=3 and t>=self.next_water_turn):
            self.shore_heading+=103.
            self.next_water_turn=t+55
        turn=angular_error(self.shore_heading,s['yaw'])
        return self._run('water','forward_jump',
            [dict(camera(-7.-s['pitch'],turn),jump=1)]+[{'jump':1,'forward':1}]*10)

    def _carry(self,s):
        # Stop broad exploration while carrying food. Short sprint-jumps on
        # a loop consume saturation; the parent interrupts as soon as eating is legal.
        if self.lunch_area is None:
            self.lunch_area=(s['x'],s['z'])
        dist=math.hypot(s['x']-self.lunch_area[0],s['z']-self.lunch_area[1])
        turn=80. if self.sprint_count%2==0 else 24.
        if dist>8: turn=self._heading(s,self.lunch_area)
        if s['stuck']>=2: turn=115.
        return self._run('travel','sprint_jump',[camera(-s['pitch'],turn),{}]+
            [{'forward':1,'jump':1,'sprint':1}]*11+[{'sneak':1}]*2)

    def choose(self,observation,s):
        p=self.prev_state
        t=s['ticks']
        prior_strike=self.pursuit.last_strike
        name=super().choose(observation,s)
        c=self.last_controller
        if c=='water':
            return self._swim(s,name)
        if c in ('meal','recipe','table_recover','light','lamp_check','mine','wall','survey_wall','rest'):
            return name
        if self.sheltering or c in ('roof','recover','relocate','roof_recovery','shelter','settle'):
            return name
        dry=abs(s['y']-round(s['y']))<.035 and s['air']>=299
        if self.no_land_since is not None:
            if not dry and t-self.last_water_tick<145:
                return self._swim(s,name)
            self.no_land_since=self.shore_heading=None
        if c not in ('survey','travel','track','brace','wood','actor','unstick'):
            return name
        rgb=pov_array(observation,128)
        bank=water_ahead(rgb)
        if dry and not bank and s['light']>=11 and (not p or abs(s['y']-p['y'])<.3):
            self.last_ground=(s['x'],s['z'])
        if name in ('equip_sword','equip_pickaxe','equip_meat'):
            return name
        if p and s['life'] < p['life']-.5 and t>=self.next_escape and s['life']>10:
            self.next_escape=t+70
            if t-self.pursuit.last_strike < 100 or s['light']<8:
                return self._run('flee','sprint_jump',[camera(-s['pitch'],158.)]+
                    [{'forward':1,'jump':1,'sprint':1}]*15)
        if c not in ('survey','travel','track','brace'):
            return name
        if c=='brace':
            return name
        # Reject a forward approach even when it came from the vision tracker.
        # Do not cancel a swing in place if a nearby animal is already in reach.
        if bank and name in ('forward','forward_jump','sprint_jump') and dry:
            self.banks_avoided+=1
            if c=='track':
                self.pursuit.cooldown=t+31
                self.pursuit.stable=0
            if t<self.next_water_turn:
                return self._run('avoid','back',[{'back':1,'sneak':1}]*7)
            self.next_water_turn=t+24
            return self._stop_and_turn(s,103.)
        if c=='track' and name=='attack':
            # Small pale silhouettes are ambiguous. Require a larger close
            # coat or a warm foreground before the first hit on such a target.
            patch=rgb[39:89,39:89].astype('float32')
            r,g,b=patch.transpose(2,0,1)
            pale=((patch.max(2)-patch.min(2)<24)&(g>120)).mean()
            warm=((r>g*1.17)&(r>b*1.16)&(r>75)&(g>r*.46)&(b>r*.39)).mean()
            if .065<pale<.30 and warm<.045 and t-prior_strike>32:
                self.pursuit.last_strike=prior_strike
                self.pursuit.strikes-=1
                self.pursuit.recent_hits-=1
                self.pursuit.cooldown=t+35
                return self._stop_and_turn(s,67.)
            if bank:
                for step in self.custom:
                    step.pop('forward',None)
                    step.pop('sprint',None)
                    step['sneak']=1
            return name
        if (s['light']<=7 and s['sky']<.5 and t>=self.next_retreat
                and (s['light']>0 or rgb[18:95,20:104].mean()<54.)):
            self.next_retreat=t+65
            angle=172.
            if self.last_ground and math.hypot(s['x']-self.last_ground[0],s['z']-self.last_ground[1])>1.:
                angle=self._heading(s,self.last_ground)
            return self._run('retreat','forward_jump',[camera(-s['pitch'],angle)]+[{'forward':1,'jump':1}]*10)
        if c=='track':
            if self.track_origin is None or t-self.track_origin[3]>75:
                self.track_origin=(s['x'],s['z'],t,t)
            x,z,start,_=self.track_origin
            if t-start>125 and math.hypot(x-s['x'],z-s['z'])<2.8 and t-self.pursuit.last_strike>24:
                self.track_origin=None
                self.pursuit.cooldown=t+88
                self.stale_tracks+=1
                return self._stop_and_turn(s,87.)
            self.track_origin=(x,z,start,t)
            return name
        if name=='sprint_jump' and s['meat'] and not self.skill_mem.ate_count:
            return self._carry(s)
        if name in TURN_MACROS:
            if self.pending in TURN_MACROS and self.pending.split('_')[1]!=name.split('_')[1]:
                self.loop_turns+=1
                if self.loop_turns%3!=0:
                    return self._run('survey','forward',[{'forward':1,'sneak':1}]*11)
            return name
        if name in ('forward','forward_jump') and c=='survey':
            self.scouts+=1
            # Sneak brakes at an edge even when a cliff is invisible at eye level.
            # Re-check the ground before climbing a step.
            if s['stuck']>=2 and self.scouts%3:
                if p and p['y']>s['y']+.25:
                    return self._stop_and_turn(s,85.)
                return self._run('survey','forward_jump',[{'jump':1,'forward':1}]*7+[{'sneak':1}]*5)
            if not dry and p and s['y']<p['y']-.4:
                return self._run('brace','sneak',[{'sneak':1}]*6)
            # Slow near drops, after a meal, and every other exploratory stride.
            if self.scouts%2 or self.skill_mem.ate_count or (p and s['y']<p['y']-.2):
                return self._run('survey','forward',[{'forward':1,'sneak':1}]*13)
            return self._run('survey','forward',[{'forward':1}]*5+[{'sneak':1}]*4)
        return name
