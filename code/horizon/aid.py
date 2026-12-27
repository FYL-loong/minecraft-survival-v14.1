"""Action-conditioned short-horizon forecasts, using only standard agent history."""
from collections import deque
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mc_rl.features import pov_array
from mc_rl.field_agent import camera
from prospect.escape import Escape, _distance
from surface import angular_error, water_ahead

HISTORY = 8
FIELDS = ('ticks', 'x', 'y', 'z', 'life', 'food', 'air', 'light', 'sky', 'yaw', 'saturation')
T, X, Y, Z, HP, FOOD, AIR, LIGHT, SKY, YAW, SAT = range(len(FIELDS))
WIDTH = 15
FORMAT = 'aid-v2'


def features(history, headings, moving):
    """Mirror-invariant coordinates along the proposed step and across its path.

    history is [batch,8,11], oldest first. Pad missing rows with the first
    observation. No proposed heading reads a coordinate from the future.
    """
    h = np.asarray(history, dtype=np.float32)
    head = np.deg2rad(np.asarray(headings, dtype=np.float32).reshape(-1, 1))
    move = np.asarray(moving, dtype=np.float32).reshape(-1, 1)
    end = h[:, -1:, :]
    age = end[:, :, T] - h[:, :, T]
    dx, dy, dz = (h[:, :, k] - end[:, :, k] for k in (X, Y, Z))
    along = -np.sin(head) * dx + np.cos(head) * dz
    lateral = np.abs(np.cos(head) * dx + np.sin(head) * dz)
    fall = np.diff(h[:, :, Y], axis=1, prepend=h[:, :1, Y])
    life = h[:, :, HP]
    dl = np.diff(life, axis=1, prepend=life[:, :1])
    valid = (age >= 0) & (age <= 120)
    values = np.stack((
        age / 80, along / 6, lateral / 6, dy / 4, fall / 2,
        life / 20, dl / 4, (h[:, :, FOOD]-18) / 4,
        (h[:, :, AIR]-300) / 40, h[:, :, LIGHT] / 15,
        h[:, :, SKY], np.abs(h[:, :, Y] - np.rint(h[:, :, Y])) * 2,
        move + np.zeros_like(age), h[:, :, SAT] / 5,
        ((h[:, :, FOOD] >= 19.95) & (h[:, :, SAT] > .01)).astype(np.float32)
    ), axis=-1)
    return np.clip(values, -2., 2.) * valid[:, :, None]


class AidNet(nn.Module):
    """Three logits for future danger, safe recovery, and immediate forward progress."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(HISTORY * WIDTH, 96), nn.SiLU(), nn.Dropout(.1),
            nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 3))

    def forward(self, x):
        return self.net(x.flatten(1))


@lru_cache(maxsize=1)
def load_aid():
    path = Path(__file__).resolve().parents[1] / 'weights' / 'aid.pt'
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['format'] != FORMAT:
        raise ValueError('Unexpected trajectory checkpoint')
    with torch.random.fork_rng(devices=[]):
        model = AidNet()
    model.load_state_dict(ck['model'])
    return model.eval()


def forecast(rows, headings, moving, model):
    seq = list(rows)[-HISTORY:]
    history = np.asarray([seq[0]] * (HISTORY-len(seq)) + seq, dtype=np.float32)
    batch = np.repeat(history[None], len(headings), axis=0)
    x = features(batch, headings, moving)
    with torch.inference_mode():
        return model(torch.from_numpy(x)).sigmoid().numpy()


class AidControl(Escape):
    """Rank reachable past footholds and a brief recovery pause after a hit."""
    def reset(self):
        super().reset()
        self.aid_views = self.aid_redirects = self.aid_waits = self.aid_resumes = 0
        self._aid_history = deque(maxlen=HISTORY)
        self._aid_hurt = deque(maxlen=4)
        self._aid_plan = None
        self._aid_model = load_aid()

    def _injury_response(self, observation, s):
        if s['life'] <= 0 or not s['alive']:
            self._escape_mode = None
            self._aid_plan = None
            return self._run('terminal', 'noop', [{}])
        self._aid_history.append(tuple(s[k] for k in FIELDS))
        if self.prev_state and self.prev_state['life'] - s['life'] > .5:
            self._aid_hurt.append((s['x'], s['y'], s['z'], s['ticks']))
        return super()._injury_response(observation, s)

    def _begin_escape(self, s):
        super()._begin_escape(s)
        self._aid_plan = None

    def _aid_candidates(self, s):
        # Prefer locations actually visited. The fallback turn is also used
        # when a ravine makes every former position vertically unreachable.
        candidates = []
        for p in reversed(self._escape_points):
            if (not 2.4 <= _distance(s, p) <= 9 or not 15 <= s['ticks'] - p[3] <= 350
                    or abs(p[1]-s['y']) > 1.6):
                continue
            if any(s['ticks'] - b[3] < 220 and math.hypot(p[0]-b[0], p[2]-b[2]) < 2
                   for b in self._aid_hurt):
                continue
            angle = math.degrees(math.atan2(s['x']-p[0], p[2]-s['z']))
            if all(abs(angular_error(angle, yaw)) > 18 for yaw, _ in candidates):
                candidates.append((angle, p))
        if not candidates or all(abs(angular_error(self._escape_yaw, a)) > 18
                                 for a, _ in candidates):
            candidates.append((self._escape_yaw, None))
        if len(candidates) == 1:
            # Even with no remembered footing, compare a retreat against
            # two oblique exits. Large turns stop for another camera check.
            for offset in (104., -104.):
                yaw = s['yaw'] + offset
                if abs(angular_error(yaw, candidates[0][0])) > 25:
                    candidates.append((yaw, None))
        return candidates

    def _aid_forecast(self, s, candidates):
        headings = [a for a, _ in candidates] + [s['yaw']]
        self.aid_views += 1
        return forecast(self._aid_history, headings, [1]*len(candidates)+[0], self._aid_model)

    def _aid_done(self, t):
        self._escape_mode = self._aid_plan = None
        self._escape_ready = t+20
        self.aid_resumes += 1

    def _escape_surface(self, observation, s, hit):
        t = s['ticks']
        age = t-self._escape_last_hit
        if t >= self._escape_end or self._escape_steps >= 12:
            return self._aid_done(t)
        prev = self.prev_state
        if hit and self._aid_plan is not None:
            self._aid_plan = None
            self._escape_mode = 'run'
            self._escape_start = (s['x'], s['y'], s['z'])
            self._escape_yaw = s['yaw'] + 112.
        if self._aid_plan is not None:
            angle, target = self._aid_plan
            if target:
                if _distance(s, target) < 1.25:
                    self.escape_returns += 1
                    target = None
                else:
                    angle = math.degrees(math.atan2(s['x']-target[0], target[2]-s['z']))
            self._aid_plan = (angle, target)
        candidates = [self._aid_plan] if self._aid_plan else self._aid_candidates(s)
        pred = self._aid_forecast(s, candidates)
        # Hazard and progress are predicted at different horizons. A slight
        # preference for known footing breaks close ties. Lock until blocked.
        costs = [risk - .25*heal - .45*advance + (.12 if p is None else 0.)
                 for (risk, heal, advance), (_, p) in zip(pred[:-1], candidates)]
        best = int(np.argmin(costs))
        if best != 0:
            self.aid_redirects += 1
        self._aid_plan = angle, target = candidates[best]
        self._escape_target = target
        self._escape_yaw = angle
        wait_risk, wait_heal, _ = pred[-1]
        stable = (abs(s['y']-round(s['y'])) < .05 and abs(prev['y']-s['y']) < .35
                  and (s['sky'] or s['light'] >= 10))
        clear = stable and age >= 24 and _distance(s, self._escape_start) >= 3.
        if clear:
            if s['life'] >= 19.95 or s['food'] < 18 or age >= 96:
                return self._aid_done(t)
            if (wait_risk < .23 and wait_heal >= .20 and
                    wait_risk - .4*wait_heal <= pred[best, 0] - .4*pred[best, 1] + .10):
                self._escape_mode = 'rest'
                self._escape_steps += 1
                self.aid_waits += 1
                return self._run('escape_rest', 'sneak', [{'sneak': 1}]*8)
        self._escape_mode = 'run'
        self._escape_steps += 1
        self.escape_moves += 1
        turn = angular_error(angle, s['yaw'])
        blocked = (self.last_controller == 'escape' and self.pending in ('forward', 'forward_jump')
                   and _distance(s, (prev['x'], 0, prev['z'])) < .35)
        self._escape_blocked = self._escape_blocked+1 if blocked else 0
        water = water_ahead(pov_array(observation, 128))
        if self._escape_blocked >= 2 or (water and abs(turn) < 40):
            self._aid_plan = (angle + 97., None)
            turn = angular_error(angle + 97., s['yaw'])
            self._escape_blocked = 0
        step = [dict(camera(12.-s['pitch'], turn), sneak=1)]
        if prev['y']-s['y'] > .45 or abs(turn) > 55 or water:
            return self._run('escape', 'sneak', step + [{'sneak': 1}]*3)
        if self._escape_blocked:
            step += [{'forward': 1, 'jump': 1}]*6
            name = 'forward_jump'
        else:
            step += [{'forward': 1, 'sprint': int(s['food'] > 6)}]*6
            name = 'forward'
        return self._run('escape', name, step + [{'sneak': 1}]*3)
