"""Diagnostic patch for ravines and cactus patches. Public first-person inputs only."""
import numpy as np

from mc_rl.features import pov_array
from mc_rl.field_agent import camera


WALK = frozenset(('forward','forward_jump','sprint_jump'))
FIELD = frozenset(('wood','actor','survey','travel','track','retreat','unstick','escape','flee'))


def hazard(rgb):
    """Find a green column over sand, or a split in the near ground with stone below."""
    if rgb.shape != (128,128,3):
        return None
    view = rgb[48:120,16:112].astype(np.int16)
    r,g,b = view.transpose(2,0,1)
    sand = (g>130) & (r>=g) & (10*r<12*g) & (g*100>b*114)
    cactus = (10*g>18*r) & (10*g>17*b) & (g>36) & (r<72) & (b<77)
    if sand[23:].mean() > .19:
        mid = cactus[:,18:-18]
        if mid.mean()>.016 and (mid.sum(0)>=9).sum() >= 3 and mid[18:].sum()>=22:
            return 'cactus'
    stone = (view.max(2)-view.min(2)<9) & (g>24) & (g<146)
    near = stone[30:,16:-16]
    # Look for narrow, dark crevices separating vegetated ledges. A single
    # pale vertical trunk and a wide flat grey surface are both insufficient.
    if (.18 < near.mean() < .88 and (near & (g[30:,16:-16]<65)).mean()>.01
            and stone[43:,10:-10].mean()>.15 and cactus[16:].mean()>.027
            and stone[30:,34:62].mean()>.11):
        return 'ravine'
    return None


class Hazards:
    def reset(self):
        super().reset()
        self.hazard_cactus = self.hazard_ravine = 0
        self._field_alert = None
        self._next_field_check = 0
        self._recent_column = -500

    def should_interrupt(self, observation, state):
        if super().should_interrupt(observation,state):
            return True
        if (self.last_controller in FIELD and self.pending in WALK and len(self.queue)%4==0
                and state['air']>=299 and state['ticks']>=self._next_field_check
                and abs(state['pitch'])<33 and not self.sheltering):
            self._field_alert = hazard(pov_array(observation,128))
            return self._field_alert is not None
        return False

    def choose(self,observation,s):
        alert,self._field_alert=self._field_alert,None
        t=s['ticks']
        if s['life']<=0 or not s['alive']:
            return self._run('terminal','noop',[{}])
        name=super().choose(observation,s)
        if (self.sheltering or self.last_controller not in FIELD or s['air']<299
                or t-self.last_water_tick < 65 or self.no_land_since is not None):
            return name
        if not alert and t>=self._next_field_check and abs(s['pitch'])<33:
            alert=hazard(pov_array(observation,128))
        if alert=='cactus':
            self._recent_column=t
        hit = self.prev_state and s['life'] < self.prev_state['life']-.5
        if alert=='cactus' or (hit and t-self._recent_column<32):
            # Step back along the last approach first, without a jump. Inspect
            # the new heading before attempting another forward displacement.
            self.hazard_cactus+=1
            self._next_field_check=t+10
            self._escape_mode=None
            return self._run('cactus_avoid','back',[{'back':1}]*5 +
                             [dict(camera(5.-s['pitch'],112.),sneak=1)] + [{'sneak':1}]*4)
        if alert=='ravine' and name in WALK:
            self.hazard_ravine+=1
            self._next_field_check=t+7
            self._escape_mode=None
            return self._run('ravine_avoid','turn_left_big',
                             [{'sneak':1}]*3+[dict(camera(9.-s['pitch'],-127.),sneak=1)]
                             +[{'sneak':1}]*3)
        return name
