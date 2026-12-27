"""RGB-only, memory-limited local pursuit option for a DAPG hunt policy.

The parent handles route scheduling, tool selection, health, swimming and eating.
All camera actions in the returned list are individual repeat=1 deltas.
"""
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import torch

from .net import PursuitNet


@lru_cache(maxsize=1)
def _read_detector():
    payload = torch.load(Path(__file__).with_name("detector.pt"),map_location="cpu",weights_only=True)
    net = PursuitNet().eval()
    net.load_state_dict(payload["model"])
    return net,float(payload["threshold"])


class Pursuit:
    def __init__(self):
        self.net,self.threshold = _read_detector()
        self.last_seen = -1000
        self.last_strike = -1000
        self.track_start = -1000
        self.cooldown = -1000
        self.sightings = 0
        self.strikes = 0
        self.last_score = 0.
        self.last_distance = 0.
        self.position = None
        self.heading = None
        self.repeats = 0

    @torch.inference_mode()
    def detect(self, rgb, tracking=False):
        x = torch.from_numpy(np.asarray(rgb,dtype=np.uint8).copy()).permute(2,0,1)[None].float()/127.5-1
        heat,depth = self.net(x)[0]
        scores = heat.sigmoid().numpy()
        yy,xx = np.mgrid[0:128:4,0:128:4]
        rank = scores - (.0024 if tracking else .0007)*np.hypot(xx-63.5,yy-63.5)
        iy,ix = np.unravel_index(rank[1:-1,1:-1].argmax(),(30,30))
        ix,iy = ix+1,iy+1
        score = float(scores[iy,ix])
        crop = np.s_[iy-1:iy+2,ix-1:ix+2]
        weights = scores[crop]**3
        weights /= max(weights.sum(),1e-9)
        u,v = float((xx[crop]*weights).sum()), float((yy[crop]*weights).sum())
        distance = float(np.exp(np.clip((depth.numpy()[crop]*weights).sum(),-.3,3.)))
        return score,u,v,distance

    def act(self,rgb128,state):
        tick = int(state["ticks"])
        if tick < self.cooldown or state.get("meat",0) or state.get("air",300)<285:
            return None
        tracking = tick-self.last_seen<=16
        score,u,v,d = self.detect(rgb128,tracking)
        self.last_score,self.last_distance = round(score,3), round(d,2)
        if score < self.threshold*(.65 if tracking else 1.):
            # Follow through the last measured bearing to collect drops after a hit.
            if tick-self.last_strike < 15 and tracking:
                return 'forward',[{"forward":1} for _ in range(5)]
            return None

        if not tracking:
            self.track_start = tick
            self.position = state['x'], state['z']
            self.repeats = 0
        if tick-self.track_start>160 or self.repeats>=14:
            self.cooldown = tick+48
            return None
        moved = math.hypot(state['x']-self.position[0],state['z']-self.position[1])
        self.position = state['x'],state['z']
        self.repeats = self.repeats+1 if moved < .16 else 0
        yaw = math.degrees(math.atan2(u-63.5,91.4))
        pitch = math.degrees(math.atan2(v-63.5,91.4))
        pitch = min(72.-state['pitch'],max(-35.-state['pitch'],pitch))
        self.heading = state['yaw']+yaw
        self.sightings += 1
        self.last_seen = tick
        strike = d<4.1 and tick-self.last_strike>=12
        if strike:
            self.strikes += 1
            self.last_strike = tick
        # Turn rapidly, then pulse attack after aim has settled.
        steps = 4 if d<4.4 else 6
        commands = []
        for t in range(steps):
            cmd = {}
            if t < 2:
                cmd['camera'] = np.asarray([pitch*.46,yaw*.48],np.float32)
            if t == 2 and strike:
                cmd['attack'] = 1
            if d>2.8 or (d>2.05 and t<2):
                cmd['forward'] = 1
                if d>5 and abs(yaw)<14:
                    cmd['sprint'] = 1
                if self.repeats>=2 and d>3:
                    cmd['jump'] = 1
            commands.append(cmd)
        return ('attack' if strike else 'forward'),commands
