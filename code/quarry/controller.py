"""Short survey of the exposed shaft walls before committing pickaxe durability.

Mixin order: QuarryControl, FloorLight, RecoveryAgent. Requires action_repeat=1.
No simulator state, world identifiers, tracker events or privileged observations.
"""
import math

import numpy as np

from mc_rl.field_agent import camera


def _turn(target, yaw):
    return (target - yaw + 180.) % 360. - 180.


def _distance(state, side):
    """Distance to the first grid face along south, west, north, east."""
    x, z = state['x'] % 1., state['z'] % 1.
    return max(.24, (1. - z, x, z, 1. - x)[side])


def _scan_pitch(distance):
    # In a narrow shaft, the floor-level block is seen at a steeper angle
    # when the player is pressed against this wall.
    return math.degrees(math.atan2(.54, distance))


def flecks(rgb, distance, pitch):
    """Look for near-black patches surrounded by grey material in a dark shaft.

    Return a likely block height (above the feet), or None. This is a visual
    heuristic. A shadow or another texture can trigger an unnecessary probe.
    """
    if rgb.shape != (128, 128, 3):
        return None
    crop = rgb[22:108, 39:89].astype(np.float32)
    bright = crop.max(axis=2)
    bg = float(np.percentile(bright, 75))
    if not 7 <= bg <= 37:
        return None
    grey = (bright - crop.min(axis=2) <= 4)
    dark = (bright <= min(7., bg * .55)) & grey
    if (bright <= min(5., bg * .4)).sum() < 8:
        return None
    if dark.mean() > .55 or grey.mean() < .62:
        return None
    # Only count connected dark pixels. Small black dots can be debris.
    patch = dark[1:, 1:] & dark[:-1, :-1] & dark[1:, :-1] & dark[:-1, 1:]
    rows = np.nonzero(patch)[0] + 22.5
    if rows.size < 9:
        return None
    angle = math.radians(pitch) + np.arctan((rows - 63.5) * math.tan(math.radians(35.)) / 64.)
    heights = 1.62 - distance * np.tan(angle)
    low = int(((heights > .05) & (heights < 1.)).sum())
    high = int(((heights >= 1.) & (heights < 1.95)).sum())
    if max(low, high) < 8:
        return None
    return .56 if low >= high else 1.4


class QuarryControl:
    """Mine in place, scan near walls, and verify placement before retrying."""

    def reset(self):
        super().reset()
        self.quarry_level = self.quarry_target = None
        self.quarry_seen = set()
        self.quarry_probes = self.quarry_hits = self.quarry_waits = 0
        self.quarry_stopped = False
        self.lamp_stock = None
        self.lamp_settled = False

    def _light(self, s):
        if self.lamp_stock is not None:
            # Inventory can rebound a few dozen ticks after an unsupported
            # placement. Permit a retry only when the actual item returns.
            if s['torch'] < self.lamp_stock:
                self.lamp_settled = True
                if s['light'] >= 9:
                    self.lit = True
                return None
            self.lamp_stock = None
            self.lamp_settled = self.lit = False
        if self.before_light is not None and s['torch'] < self.before_light:
            self.lamp_stock, self.before_light = self.before_light, None
            self.lit = s['light'] >= 9
            # Keep the torch and its surrounding floor visible in the replay.
            return self._run('lamp_check', 'sneak', [camera(82. - s['pitch'], 0.)] +
                             [{'sneak': 1}] * 64)
        return super()._light(s)

    def _stop_quarry(self):
        self.quarry_stopped = self.finished_mining = True
        self.quarry_target = None
        return self._run('rest', 'sneak', [{'sneak': 1}] * 80)

    def _side(self, s, side, height):
        self.wall_count += 1
        self.swings += 1
        pitch = math.degrees(math.atan2(1.62 - height, _distance(s, side)))
        # A wooden pick needs a longer burst on ore than on regular stone.
        # Remain in the original column so no blind steps enter unlit space.
        return self._run('wall', 'chop',
                         [camera(pitch - s['pitch'], _turn(90 * side, s['yaw'])), {}, {}] +
                         [{'attack': 1}] * 49 + [{}] * 12)

    def _shaft(self, rgb, s):
        m = self.skill_mem
        anchor = m.dig_anchor
        depth = m.shaft_depth
        if not self.sheltering or not anchor or not s['sealed'] or s['sky'] >= .5 or depth < 2:
            self.quarry_target = None
            return super()._shaft(rgb, s)
        if (math.hypot(s['x'] - anchor[0], s['z'] - anchor[2]) > 1.5
                or s['y'] > anchor[1] - 1):
            return super()._shaft(rgb, s)

        if (self.quarry_stopped or self.finished_mining or self.lamp_settled or m.torch_placed
                or not s['wooden_pickaxe'] or s['life'] < 13 or s['food'] <= 5
                or self.swings >= 52 or self.stalled >= 3 or s['ticks'] >= 18500):
            return self._stop_quarry()
        if self.prev_state and self.last_controller in ('mine', 'wall', 'survey_wall'):
            if (self.prev_state['y'] - s['y'] > 3.1 or self.prev_state['life'] > s['life'] + .5
                    or (s['light'] > 8 and self.prev_state['light'] < 3)):
                return self._stop_quarry()
        if s['hand'] != 'wooden_pickaxe':
            return self._run('mine', 'equip_pickaxe')
        if abs(s['y'] - round(s['y'])) > .05:
            # Wait briefly for a falling block or player to settle.
            self.quarry_waits += 1
            if self.quarry_waits > 5:
                return self._stop_quarry()
            return self._run('survey_wall', 'sneak', [{'sneak': 1}] * 6)

        self.quarry_waits = 0
        self.current_goal = 'torch'
        y = int(round(s['y']))
        if self.quarry_level != y:
            self.quarry_level = y
            self.quarry_seen.clear()
            self.quarry_target = None
        if self.quarry_target is not None:
            side, self.quarry_target = self.quarry_target, None
            d = _distance(s, side)
            if abs(_turn(90 * side, s['yaw'])) < 4 and abs(_scan_pitch(d) - s['pitch']) < 4:
                hit = flecks(rgb, d, s['pitch'])
                if hit is not None:
                    self.quarry_hits += 1
                    self.wall_levels[y] += 1
                    return self._side(s, side, hit)
        # Observe up to four faces per descent without consuming the pick.
        # Do not cut a side entrance directly under a shallow shelter.
        if (depth >= 5 and y >= 34 and s['light'] <= 5 and self.quarry_probes < 80
                and len(self.quarry_seen) < 4):
            side = min((i for i in range(4) if i not in self.quarry_seen),
                       key=lambda i: abs(_turn(90 * i, s['yaw'])))
            self.quarry_seen.add(side)
            self.quarry_target = side
            self.quarry_probes += 1
            angle = _scan_pitch(_distance(s, side))
            return self._run('survey_wall', 'look_down',
                             [camera(angle - s['pitch'], _turn(90 * side, s['yaw']))] + [{}] * 4)
        if y <= 34 or depth >= 34:
            return self._stop_quarry()
        # The actor may opt for a sparse blind probe if texture evidence is
        # absent. Rotate the sampled axis rather than aliasing two-block drops.
        if (depth >= 5 and not self.wall_levels[y] and self.wall_count < 9
                and self.stalled == 0 and s['light'] <= 5):
            self.wall_levels[y] += 1
            if self._policy(rgb, s, ['dig_down', 'chop']) == 'chop':
                return self._side(s, (y // 2) % 4, .56)
        self.swings += 1
        return self._run('mine', 'dig_down',
                         [camera(89.5 - s['pitch'], 0.), {}, {}] +
                         [{'attack': 1}] * 52 + [{}] * 9)
