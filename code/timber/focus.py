"""Reach-aware follow-through and recovery after an unproductive look."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from wood.focus import Focus, _turn
from .net import ReachNet


@lru_cache(maxsize=1)
def _load():
    net = ReachNet()
    net.load_state_dict(torch.load(Path(__file__).with_name('reach.pt'),
                                   weights_only=True, map_location='cpu'))
    return net.eval()


@torch.inference_mode()
def reach(rgb):
    # Score centers 16,20,...,112 so the camera geometry stays identical.
    image = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1).float()[None] / 255
    x = F.pad(image, (5,5,5,5), mode='replicate')
    p = _load()(x).softmax(1)
    assert p.shape == (1,3,25,25)
    score = p[:,2] + .7 * p[:,1]
    return score[0].numpy(), F.avg_pool2d(score,3,1,1)[0].numpy(), p[0].numpy()


class ReachFocus(Focus):
    def __init__(self):
        super().__init__()
        self.reach_data = None
        self.progress = 0
        self.bare_tries = self.advances = 0
        self.last_scan_step = -500
        self.last_align = 0
        self.reversals = 0

    def _scores(self, rgb):
        if self.reach_data is None:
            self.reach_data = reach(rgb)
        return self.reach_data[:2]

    def act(self, rgb128, state, proposed_macro):
        t = state['ticks']
        if state['log'] > self.last_log:
            self.progress = t
            self.advances = self.bare_tries = self.reversals = 0
        self.reach_data = None
        answer = super().act(rgb128, state, proposed_macro)
        if state['air'] < 285 or state['life'] < 12 or state['log'] >= 3:
            return answer
        if proposed_macro.startswith(('equip_', 'craft_', 'place_')):
            return answer
        if answer and answer[0] in ('turn_left','turn_right'):
            direction = 1 if answer[0]=='turn_right' else -1
            self.reversals = self.reversals + 1 if direction == -self.last_align else 0
            self.last_align = direction
            if self.reversals >= 2:
                self.reversals = 0
                # Lateral over-correction at short range. Keep the bearing,
                # bring the target closer, then obtain a fresh prediction.
                return 'forward', [{'forward':1,'sneak':1}]*5+[{}]*2
        if answer and answer[0] != 'chop':
            return answer
        if self.reach_data is None:
            self._scores(rgb128)
        _, support, probs = self.reach_data
        background, far, near = probs[:,12,12]
        if answer and near > .48:
            return answer
        if (far > .35 and near < .48 and support[12,12]>.24 and
                abs(state['pitch']) < 44 and self.advances < 3):
            self.advances += 1
            self.holding = False
            return 'forward', [{'forward':1}]*7+[{}]*2
        if answer:
            return answer
        if proposed_macro == 'chop' and near < .25 and t-self.progress > 310:
            # Let the first short swing clear an obstructing leaf. Do not
            # repeatedly commit 64 ticks to a confidently non-wood texture.
            self.bare_tries += 1
            if self.bare_tries % 4:
                return 'forward_jump', _turn(-state['pitch'], 32. if state['stuck']>=2 else 0.)[1]+[
                    {'forward':1,'jump':1}]*8
        if t-self.progress > 710 and t-self.last_scan_step > 50 and self.aim_count == 0:
            # Repeated failures in a barren area: head toward green vegetation,
            # penalize blue water and avoid digging in sand while looking for logs.
            self.last_scan_step = t
            if abs(state['pitch'])>26:
                return _turn(-state['pitch'],0.)
            r,g,b = rgb128[27:89].astype('float32').transpose(2,0,1)
            green = (g>r*1.16)&(g>b*1.16)&(g>35)
            water = (b>g*1.45)&(b>65)&(b>r*1.5)
            scores = [float(green[:,i:i+42].mean()-water[:,i:i+42].mean()) for i in (0,43,86)]
            yaw = (-25., 0., 25.)[int(np.argmax(scores))] if max(scores) > .035 else 47.
            if state['stuck']>=3: yaw=81.
            return 'forward_jump', _turn(-state['pitch'],yaw)[1]+[{'forward':1,'jump':1}]*12
        return None
