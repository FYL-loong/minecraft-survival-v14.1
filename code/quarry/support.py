"""When a vertical dig opens into a cave, try to rebuild a floor underneath."""
import numpy as np

from mc_rl.field_agent import camera


def open_view(rgb):
    # Close block faces usually have large flat texels in the native image.
    # Distant floors and overhangs show much finer texture. This is a warning,
    # not a depth measurement. Use only when scanning the wall of a dark shaft.
    mid = rgb[24:103,24:103].mean(axis=2,dtype=np.float32)
    edges = [float((np.abs(np.diff(mid,axis=k)) > .9).mean()) for k in (0,1)]
    return min(edges) > .43 and mid.std() > 3.1 and 8. < mid.mean() < 36.


class Support:
    def reset(self):
        super().reset()
        self.escape_to = None
        self.placement_attempts = 0
        self.emergency_climbs = 0
        self.probe_start = None
        self.stable_waits = 0
        self.void_checks = 0

    def should_interrupt(self, observation, state):
        if super().should_interrupt(observation,state):
            return True
        if self.pending != 'dig_down' or self.prev_state is None:
            return False
        # Release the attack as soon as the first shallow floor gives way.
        # Previously a single burst could dig through a cave roof as well.
        if self.last_controller=='shelter' and self.skill_mem.shaft_depth>=1.5:
            return self.prev_state['y']-state['y']>.42
        return False

    def _support(self,s):
        if self.escape_to is None:
            return None
        if (s['y'] >= self.escape_to-.15 or self.placement_attempts>=6
            or (not s['dirt'] and not s['cobblestone'])):
            self.escape_to=None
            return None
        item='cobblestone' if s['cobblestone'] else 'dirt'
        self.placement_attempts+=1
        # Use one item per jump; inventory and attained height are observed
        # again before another attempt. Never count this as sealing the roof.
        return self._run('support','sneak',[camera(89.8-s['pitch'],0.),{}]+
            [{'jump':1}]*5+[{'place':item}]+[{}]*5+[{'sneak':1}]*3)

    def _shaft(self,rgb,s):
        prev=self.prev_state
        m=self.skill_mem
        if self.sheltering and m.dig_anchor and s['air']>=299:
            fall=(prev['y']-s['y']) if prev else 0.
            if self.last_controller in ('shelter','mine','wall') and fall>3.1:
                self.escape_to=min(prev['y']-1.,s['y']+5.)
                self.finished_mining=self.quarry_stopped=True
                self.emergency_climbs+=1
            if (self.last_controller=='survey_wall' and m.shaft_depth>=6 and s['light']<=5
                and not self.lamp_settled and not self.quarry_stopped and open_view(rgb)):
                self.void_checks+=1
                # Require a second view before abandoning a vein.
                if self.probe_start is not None and abs(s['y']-self.probe_start)<=2.5:
                    self.escape_to=s['y']+3.
                    self.finished_mining=self.quarry_stopped=True
                    self.emergency_climbs+=1
                self.probe_start=s['y']
            if abs(s['y']-round(s['y']))>.06 and self.stable_waits<3 and self.last_controller in ('shelter','support','settling'):
                self.stable_waits+=1
                return self._run('settling','sneak',[{'sneak':1}]*6)
            self.stable_waits=0
            action=self._support(s)
            if action: return action
        return super()._shaft(rgb,s)
