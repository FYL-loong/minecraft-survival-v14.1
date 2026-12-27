"""Survey exposed shaft faces and sample promising stone from a fixed column.

Use after Support and before QuarryControl. Pose and RGB are standard observations.
"""
import math
from collections import Counter

import numpy as np

from mc_rl.field_agent import camera
from quarry.controller import _distance, _turn


def dark_texels(rgb):
    """Dark neutral clusters on grey rock under low light. Reject colored dirt."""
    if rgb.shape != (128, 128, 3):
        return np.empty((0, 2), dtype=int)
    v = rgb.max(axis=2)
    neutral = v == rgb.min(axis=2)
    core = neutral & (v >= 3) & (v <= 5)
    if core.sum() < 16 or core.mean() > .50:
        return np.empty((0, 2), dtype=int)
    # Require several adjacent pixels, and light grey material in the same view.
    if (neutral & (v >= 8) & (v <= 25)).mean() < .12:
        return np.empty((0, 2), dtype=int)
    count = sum(core[i:i+126, j:j+126].astype(np.uint8) for i in range(3) for j in range(3))
    return np.argwhere((count >= 7) & core[1:-1, 1:-1]) + 1


def rays(points, pitch, yaw):
    """Project native pixels to the Minecraft x, vertical and z axes."""
    p, a = math.radians(pitch), math.radians(yaw)
    v, u = ((points - 63.5) * (math.tan(math.radians(35.)) / 64.)).T
    forward = math.cos(p) - v * math.sin(p)
    return (-math.sin(a)*forward - math.cos(a)*u,
            -math.sin(p) - v*math.cos(p),
            math.cos(a)*forward - math.sin(a)*u)


def faces(rgb, s):
    """Vote by nearest wall and height. Downward views include all four sides."""
    points = dark_texels(rgb)
    if len(points) < 8:
        return Counter()
    x, y, z = rays(points, s['pitch'], s['yaw'])
    dist = np.array([_distance(s, i) for i in range(4)])[:, None]
    times = dist / np.maximum(np.array([z, -x, -z, x]), 1.e-5)
    side = np.argmin(times, axis=0)
    height = 1.62 + np.min(times, axis=0)*y
    valid = (height >= .03) & (height <= 1.97)
    ids = 2*side[valid] + (height[valid] >= 1.)
    return Counter({divmod(i, 2): int(n) for i, n in enumerate(np.bincount(ids)) if n >= 8})


def stone_score(rgb):
    # Prefer a close grey stone face to soil or a hole for an exploratory window.
    area = rgb[20:75, 32:96]
    v = area.max(axis=2)
    grey = (area.min(axis=2) == v) & (v >= 6) & (v <= 20)
    return float(grey.mean()) if v.std() > .8 else 0.


class OreSearch:
    _ore_predict = staticmethod(faces)
    def reset(self):
        super().reset()
        self.ore_views = self.ore_targets = self.ore_exposures = 0
        self.ore_rechecks = self.ore_followups = self.ore_brakes = 0
        self.ore_votes = Counter()
        self.ore_rock = {}
        self.ore_cut = set()
        self.ore_pending = None
        self.ore_level = None
        self.ore_seen = set()

    def _ore_bore(self, s, yaw, pitch, ticks):
        self.swings += 1
        self.wall_count += 1
        return self._run('wall', 'chop',
                         [camera(pitch-s['pitch'], _turn(yaw, s['yaw'])), {}, {}] +
                         [{'attack': 1}]*ticks + [{}]*12)

    def _ore_probe(self, s, side, upper, exploratory=False):
        height = 1.52 if upper else .55
        pitch = math.degrees(math.atan2(1.62-height, _distance(s, side)))
        self.ore_cut.add((side, upper))
        self.ore_pending = side, upper
        if exploratory:
            self.ore_exposures += 1
        else:
            self.ore_targets += 1
            self.quarry_hits += 1
        return self._ore_bore(s, side*90., pitch, 29 if exploratory else 49)

    def _ore_check(self, rgb, s):
        """Observe a newly opened window. One more strike only on visual evidence."""
        side, upper = self.ore_pending
        self.ore_pending = None
        if abs(_turn(90.*side, s['yaw'])) > 5:
            return
        self.ore_rechecks += 1
        points = dark_texels(rgb)
        if len(points) < 12 or self.ore_followups >= 4:
            return
        points = points[np.all((points >= 18) & (points < 110), axis=1)]
        if len(points) < 12:
            return
        # Aim at the dark patch closest to the center, through the existing opening.
        target = points[np.argmin(((points-63.5)**2).sum(1))]
        x, y, z = (v[0] for v in rays(target[None, :], s['pitch'], s['yaw']))
        yaw = math.degrees(math.atan2(-x, z))
        pitch = math.degrees(math.atan2(-y, math.hypot(x, z)))
        distance = _distance(s, side) / max(.01, (z, -x, -z, x)[side])
        if not upper+.03 < 1.62+y*distance < upper+.97:
            return
        self.ore_followups += 1
        return self._ore_bore(s, yaw, pitch, 49)

    def _shaft(self, rgb, s):
        m = self.skill_mem
        anchor = m.dig_anchor
        y = int(round(s['y']))
        # Leave shelter construction, escape, tool selection, light and rest to v8.
        if (not self.sheltering or not anchor or not s['sealed'] or s['sky'] >= .5 or
                m.shaft_depth < 4 or s['y'] > anchor[1]-1 or
                math.hypot(s['x']-anchor[0], s['z']-anchor[2]) > 1.5 or
                self.quarry_stopped or self.finished_mining or self.lamp_settled or
                m.torch_placed or not s['wooden_pickaxe'] or s['hand'] != 'wooden_pickaxe'
                or s['life'] < 13 or s['food'] <= 5 or self.swings >= 52
                or self.stalled >= 3 or s['ticks'] >= 18500 or abs(s['y']-y) > .05):
            self.ore_pending = None
            return super()._shaft(rgb, s)
        prev = self.prev_state
        if (s['air'] < 290 or s['light'] > 5 or (prev and
                (prev['life'] > s['life']+.5 or prev['y']-s['y'] > 3.1))):
            self.ore_brakes += 1
            return self._stop_quarry()
        self.current_goal = 'torch'
        if y != self.ore_level:
            self.ore_level = y
            self.ore_rock.clear()
            self.ore_seen.clear()
            self.ore_cut.clear()
            self.ore_votes.clear()
            self.ore_pending = self.quarry_target = None
            self.quarry_waits = 0
        if self.ore_pending is not None:
            extra = self._ore_check(rgb, s)
            if extra:
                return extra
        elif self.last_controller in ('mine', 'survey_wall'):
            self.ore_views += 1
            self.ore_votes.update(self._ore_predict(rgb, s))
            if self.last_controller == 'survey_wall':
                side = round(s['yaw']/90.) % 4
                if abs(_turn(side*90., s['yaw'])) < 5:
                    self.ore_rock[side] = stone_score(rgb)
        for (side, upper), votes in self.ore_votes.most_common():
            if (side, upper) not in self.ore_cut and len(self.ore_cut) < 3:
                return self._ore_probe(s, side, upper)
        if len(self.ore_seen) < 4 and self.quarry_probes < 120:
            side = min(set(range(4))-self.ore_seen, key=lambda i: abs(_turn(i*90., s['yaw'])))
            self.ore_seen.add(side)
            self.quarry_probes += 1
            # The near-vertical descent frame already covered the lower wall.
            # Look more horizontally than v8 to expose the upper block's texture.
            pitch = math.degrees(math.atan2(.29, _distance(s, side)))
            return self._run('survey_wall', 'look_down',
                             [camera(pitch-s['pitch'], _turn(90.*side, s['yaw']))]+[{}]*4)
        if y <= 34 or m.shaft_depth >= 34:
            return self._stop_quarry()
        if (not self.ore_cut and self.ore_rock and self.ore_exposures < 3
                and (self._last_window is None or self._last_window-y >= 6)
                and self.wall_count < 19 and not self.stalled):
            # Alternate the sampled axis between levels. Keep the lower block
            # intact to avoid stepping into a side opening.
            side = max(self.ore_rock, key=lambda i: (self.ore_rock[i], (i-y//2) % 4))
            if self.ore_rock[side] > .75 and self._policy(rgb, s, ['dig_down','chop']) == 'chop':
                return self._ore_probe(s, side, 1, exploratory=True)
        self.swings += 1
        return self._run('mine', 'dig_down', [camera(89.5-s['pitch'], 0.), {}, {}] +
                         [{'attack': 1}]*52 + [{}]*9)
