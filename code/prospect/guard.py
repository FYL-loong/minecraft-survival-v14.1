"""Aim emergency roofs from measured position and limit repeated failed attempts."""
import math
from mc_rl.field_agent import camera


def roof_action(s, attempt):
    # Aim for the side of the block directly above the head. The grid planes
    # are known, but whether there is an adjacent face is not.
    x, z = s['x'] % 1, s['z'] % 1
    faces = (1-z, x, z, 1-x)
    side = sorted(range(4), key=lambda i: abs(faces[i]-.5))[attempt % 4]
    turn = (90.*side - s['yaw'] + 180.) % 360. - 180.
    height = 2.48 if attempt < 4 else 2.76
    pitch = -math.degrees(math.atan2(height - 1.62, max(.1, faces[side])))
    item = 'dirt' if s['dirt'] >= 1 else 'cobblestone'
    return [dict(camera(pitch-s['pitch'], turn), sneak=1)] + [{'sneak': 1}]*7 + [
        {'sneak': 1, 'place': item}] + [{'sneak': 1}]*10


class ShaftGuard:
    """Bound work on a failed roof after the initial v8 attempts."""
    def reset(self):
        super().reset()
        self.roof_retries = self.roof_aborts = 0
        self.retry_depth = None

    def _shaft(self, rgb, s):
        m = self.skill_mem
        stable = (self.sheltering and m.dig_anchor and self.seal_failures >= 3
                  and m.shaft_depth >= 3 and s['air'] >= 299 and s['life'] >= 12
                  and abs(s['y']-round(s['y'])) < .04
                  and math.hypot(s['x']-m.dig_anchor[0],s['z']-m.dig_anchor[2]) <= 1.3
                  and m.dig_anchor[1]-s['y'] >= 2.9)
        if not stable or (s['sealed'] and s['sky'] < .5) or self.escape_to is not None:
            return super()._shaft(rgb,s)
        if self.roof_retries < 8 and s['dirt'] + s['cobblestone'] >= 1:
            action = roof_action(s,self.roof_retries)
            self.roof_retries += 1
            self.retry_depth = m.shaft_depth
            return self._run('roof','seal_above',action)
        if (self.retry_depth is not None and self.seal_failures >= 8
                and m.shaft_depth <= self.retry_depth+.25 and self.stalled >= 2):
            # No progress with either orientation or depth. Do not let a
            # stale depth counter or an exhausted pick drive an endless loop.
            self.roof_aborts += 1
            return self._run('roof_recovery','sneak',[{'sneak':1}]*45)
        return super()._shaft(rgb,s)
