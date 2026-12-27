"""RGB-only, bounded follow-through around a DAPG wood decision.

The parent owns the choice of task, health checks, crafting and queue interruption.
Each returned list contains individual repeat=1 ticks, including camera settling.
"""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .net import TrunkNet


@lru_cache(maxsize=1)
def _detector():
    model = TrunkNet()
    path = Path(__file__).with_name('trunk.pt')
    model.load_state_dict(torch.load(str(path), map_location='cpu', weights_only=True))
    return model.eval()


@torch.no_grad()
def scores(rgb):
    # Scores correspond to pixel centers 16, 20, ..., 112 on both axes.
    image = np.array(rgb[3:-3, 3:-3], copy=True, order='C')
    x = torch.from_numpy(image).permute(2, 0, 1).float()[None] / 255
    values = _detector()(x).sigmoid()
    neighborhood = F.avg_pool2d(values, 3, 1, 1)
    return values[0].numpy(), neighborhood[0].numpy()


def _turn(dp, dy):
    if abs(dy) > abs(dp):
        name = 'turn_right' if dy > 0 else 'turn_left'
    else:
        name = 'look_down' if dp > 0 else 'look_up'
    return name, [{'camera': np.array([dp, dy], dtype=np.float32)}, {}, {}]


def _aim(pitch, iy, ix):
    # Approximate the 70 degree vertical Minecraft FOV. Re-check with fresh RGB
    # before committing to a hold, especially near vertical camera angles.
    x, y = (ix - 12) * 4 / 92., (iy - 12) * 4 / 92.
    p = math.radians(pitch)
    forward = math.cos(p) - y * math.sin(p)
    down = math.sin(p) + y * math.cos(p)
    dp = math.degrees(math.atan2(down, math.hypot(x, forward))) - pitch
    dy = math.degrees(math.atan2(x, forward))
    return _turn(float(np.clip(dp, -25, 25)), float(np.clip(dy, -25, 25)))


Y, X = np.indices((25, 25))
DIST = np.hypot(Y - 12, X - 12)


class Focus:
    """Short visual commitments, released on progress, loss of target or timeout."""
    def __init__(self):
        self.last_log = 0
        self.holding = False
        self.walked = False
        self.gain_tick = -10000
        self.strike_tick = -10000
        self.retry_at = 0
        self.aim_count = self.holds = self.scan = 0
        self.origin = None
        self.escapes = 0
        self.diagnostics = {}

    def _release(self, t):
        self.holding = self.walked = False
        self.holds = self.aim_count = 0
        self.gain_tick = self.strike_tick = -10000
        self.retry_at = t + 70

    def _scores(self, rgb):
        return scores(rgb)

    def act(self, rgb128, state, proposed_macro):
        """Return None for DAPG, or (standard macro name, repeat=1 overrides)."""
        t, logs = int(state['ticks']), int(state['log'])
        pitch = float(state['pitch'])
        x, z = float(state['x']), float(state['z'])
        gained = logs > self.last_log
        self.last_log = logs
        if (logs >= 3 or state.get('air', 300) < 275 or state.get('life', 20) < 12
                or proposed_macro.startswith(('craft_', 'place_', 'equip_'))):
            self._release(t)
            return None
        if gained:
            self.gain_tick = t
            self.retry_at = self.aim_count = self.holds = self.scan = 0
            self.holding = self.walked = False
            self.origin = None
        if self.origin is None or math.hypot(x - self.origin[0], z - self.origin[1]) > .8:
            self.origin = (x, z, t)
        if t - self.origin[2] > 350 and t - self.gain_tick > 230:
            # DAPG can alternate yaw or hit the ground at one point indefinitely.
            self.origin = None
            self.escapes += 1
            self._release(t)
            yaw = 72. if self.escapes % 2 else -86.
            return 'forward_jump', _turn(-pitch, yaw)[1] + [{'forward': 1, 'jump': 1}] * 14
        if t < self.retry_at:
            return None
        if self.holding:
            self.holding = False
            if t - self.strike_tick <= 95 and not self.walked:
                # Broken blocks can drop just outside pickup distance.
                self.walked = True
                return 'forward', [{'forward': 1}] * 8 + [{}] * 3
        near_gain = t - self.gain_tick < 185
        locked = near_gain or t - self.strike_tick < 115
        if self.holds >= 2:
            self._release(t)
            return None

        wood, area = self._scores(rgb128)
        center, support = float(wood[12, 12]), float(area[12, 12])
        self.diagnostics = dict(center=round(center, 3), support=round(support, 3),
                                locked=locked, gained=gained)
        chop = proposed_macro == 'chop'
        direct = (center >= .90 and support >= .48)
        agreed = (chop or locked) and center >= .60 and support >= .36
        if direct or agreed:
            self.holding = True
            self.holds += 1
            self.strike_tick = t
            self.aim_count = 0
            # A single ordinary 48-tick chop can end before the block breaks.
            # A continuous hold also avoids resetting accumulated block damage.
            return 'chop', [{'attack': 1}] * 72 + [{}, {}]

        if self.aim_count >= 5:
            self._release(t)
            return None

        # Enter alignment only for a coherent cluster of high-confidence pixels.
        # Prefer the same column after collecting, avoiding switches to nearby trees.
        candidates = ((wood >= (.78 if locked else .93)) &
                      (area >= (.58 if locked else .80)) &
                      (DIST >= 1.4) & (DIST <= 12.5))
        if locked:
            candidates &= abs(X - 12) <= 7
        if candidates.any():
            ranking = area + .35 * wood - .026 * DIST - (.04 if locked else .004) * abs(X - 12)
            iy, ix = np.unravel_index(np.where(candidates, ranking, -np.inf).argmax(), ranking.shape)
            self.aim_count += 1
            return _aim(pitch, iy, ix)

        if near_gain:
            # From close range the next block on the same trunk may be offscreen.
            # Check above, overhead, then the stump while keeping the yaw fixed.
            probes = (-40., -77., 44.)
            while self.scan < len(probes):
                target = probes[self.scan]
                self.scan += 1
                if abs(target - pitch) >= 12.:
                    return _turn(target - pitch, 0.)
            self._release(t)
            if abs(pitch) > 24.:
                return _turn(-pitch, 0.)
        elif self.walked:
            self._release(t)
            if abs(pitch) > 30.:
                return _turn(-pitch, 0.)
        else:
            self.aim_count = 0
        return None
