"""Reconcile the present shaft with historical progress after a climb or flood."""
import math


class Footing:
    def reset(self):
        super().reset()
        self.depth_updates = self.torch_delays = 0
        self._footing_attempts = self._footing_restarts = 0

    def _light(self,s):
        # Never consume placement attempts while bobbing, immediately after
        # swimming or on unverified ground outside the sealed shelter. A
        # pending transaction still needs to observe inventory consumption.
        if (s['torch'] and not self.lamp_settled and self.before_light is None
                and self.lamp_stock is None and not self.skill_mem.torch_placed
                and (s['air']<299 or not s['sealed'] or s['sky']>=.5
                     or self.no_land_since is not None or s['ticks']-self.last_water_tick < 100
                     or abs(s['y']-round(s['y'])) > .05)):
            self.torch_delays += 1
            return None
        return super()._light(s)

    def _shaft(self,rgb,s):
        m=self.skill_mem
        anchor=m.dig_anchor
        if self.sheltering and anchor and not s['sealed'] and s['air']>=299:
            depth=max(0.,anchor[1]-s['y'])
            delta=math.hypot(anchor[0]-s['x'],anchor[2]-s['z'])
            # SkillMemory otherwise stores a maximum. Keep tracker accounting
            # intact, but don't aim at a roof above an abandoned hole.
            if delta<=1.5 and m.shaft_depth-depth>.65 and abs(s['y']-round(s['y']))<.05:
                self.depth_updates+=1
                m.shaft_depth=depth
                self.seal_tries=self.stalled=0
            if delta>1.5 and self.escape_to is None and self._footing_restarts<3:
                self._footing_restarts+=1
                m.dig_anchor,m.shaft_depth=None,0.
                self.seal_tries=self.stalled=0
            if self.last_controller=='roof':
                self._footing_attempts+=1
                if self._footing_attempts>=8 and self._footing_restarts<3 and self.escape_to is None:
                    # A new opening out of the same hole can invalidate the
                    # anchor even without horizontal movement. Rebuild it.
                    m.dig_anchor,m.shaft_depth=None,0.
                    self.seal_tries=self.stalled=0
                    self._footing_attempts=0
                    self._footing_restarts+=1
        return super()._shaft(rgb,s)
