"""RGB-only coal detection on the visible faces of a one-block-wide shaft."""
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from prospect.ore import OreSearch, dark_texels, faces, rays
from quarry.controller import _distance, _turn

WEIGHT = Path(__file__).resolve().parents[1] / 'weights' / 'mineral.pt'
TILE = 24
# MineRL training camera uses the wide view. Calibrated on training shots:
# the floor one block wide at 1.62 m is about 18-19 pixels, not 56.
FOCAL = 64. / math.tan(math.radians(65.))
_axis = (np.arange(TILE, dtype=np.float32)+.5) / TILE
_u, _v = np.meshgrid(_axis, 1.-_axis)
# South, west, north, east. Both heights share the same local texture axes.
_X = np.repeat(np.stack([1.-_u, _u*0., _u, _u*0.+1.]), 2, axis=0)
_Z = np.repeat(np.stack([_u*0.+1., 1.-_u, _u*0., _u]), 2, axis=0)
_Y = np.stack([_v, _v+1.] * 4) - 1.62


def wide_rays(points, pitch, yaw):
    """Map pixel offsets into the coordinates expected by the v9 ray helper."""
    scaled = 63.5 + (points-63.5)*64./(FOCAL*math.tan(math.radians(35.)))
    return rays(scaled, pitch, yaw)


def through_opening(rgb, s, side, high):
    """Check the aperture itself. An open wall is outside the CNN training setup."""
    points = dark_texels(rgb)
    if len(points) < 12:
        return
    x, y, z = wide_rays(points, s['pitch'], s['yaw'])
    ray = (z, -x, -z, x)[side]
    travel = _distance(s, side) / np.maximum(.01, ray)
    height = 1.62 + travel*y
    offset = (s['x'] % 1.) + x*travel if side % 2 == 0 else (s['z'] % 1.) + z*travel
    visible = np.flatnonzero((ray > .01) & (offset > .04) & (offset < .96)
                             & (height > high+.04) & (height < high+.96))
    if len(visible) < 12:
        return
    i = visible[((points[visible]-63.5)**2).sum(1).argmin()]
    yaw = math.degrees(math.atan2(-x[i], z[i]))
    pitch = math.degrees(math.atan2(-y[i], math.hypot(x[i], z[i])))
    return yaw, pitch


def project(rgb, s):
    """Inverse-project nearby wall centers to fixed-size texture samples.

    Return face ids 2*side + height and uint8 [R,G,B,visibility] crops.
    Invalid pixels are zero. No map, absolute location or depth sensor is used.
    """
    if rgb.shape != (128, 128, 3):
        return np.empty(0, dtype=int), np.empty((0, TILE, TILE, 4), dtype=np.uint8)
    a, p = math.radians(s['yaw']), math.radians(s['pitch'])
    x, z = _X - (s['x'] % 1.), _Z - (s['z'] % 1.)
    front = z*math.cos(a) - x*math.sin(a)
    depth = front*math.cos(p) - _Y*math.sin(p)
    scale = FOCAL / np.maximum(depth, .01)
    ix = 64. - (x*math.cos(a)+z*math.sin(a))*scale
    iy = 64. - (_Y*math.cos(p)+front*math.sin(p))*scale
    valid = (depth > .10) & (ix >= 1.) & (ix < 127.) & (iy >= 1.) & (iy < 127.)
    # Side views can include slivers from the wall behind the player.
    # Use the targeted side only. A downward shot still covers all sides.
    if s['pitch'] < 70.:
        aimed_side = round(s['yaw']/90.) % 4
        valid[(np.arange(8)//2) != aimed_side] = False
    ids = np.flatnonzero(valid.sum(axis=(1, 2)) >= 58)
    mask = valid[ids]
    tiles = np.zeros((len(ids), TILE, TILE, 4), dtype=np.uint8)
    tiles[mask, :3] = rgb[iy[ids][mask].astype(int), ix[ids][mask].astype(int)]
    tiles[mask, 3] = 1
    return ids, tiles


class MineralNet(nn.Module):
    """Classify canonical face textures, trained only on camera samples."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(6, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1), nn.ReLU())
        self.classifier = nn.Sequential(nn.Linear(128, 48), nn.ReLU(), nn.Linear(48, 1))

    def forward(self, tiles):
        z = tiles.float().permute(0, 3, 1, 2)
        rgb, valid = z[:, :3], z[:, 3:]
        hi, lo = rgb.amax(1, keepdim=True), rgb.amin(1, keepdim=True)
        x = torch.cat([(rgb.clamp(max=28.) - 11.*valid) / 8., valid,
                       (hi-lo).clamp(max=8.)/4., (hi-5.*valid).abs().clamp(max=8.)/4.], 1)
        h = self.features(x)
        return self.classifier(torch.cat((h.mean((2, 3)), h.amax((2, 3))), 1)).squeeze(1)


def load_mineral(file=WEIGHT):
    try:
        ckpt = torch.load(file, map_location='cpu', weights_only=True)
    except TypeError:  # PyTorch versions predating weights_only
        ckpt = torch.load(file, map_location='cpu')
    model = MineralNet()
    model.load_state_dict(ckpt['model'])
    threshold = float(ckpt['threshold'])
    if not 0. < threshold < 1.:
        raise ValueError('Invalid mineral threshold')
    return model.eval(), threshold


class MineralControl(OreSearch):
    """Delegate digging and all guards to OreSearch. Replace its face votes."""
    def reset(self):
        super().reset()
        self.mineral_calls = self.mineral_candidates = 0
        self.mineral_targets = self.mineral_fallbacks = 0
        self._mineral_sides = set()
        self._mineral_y = None

    @torch.no_grad()
    def _ore_predict(self, rgb, s):
        y = round(s['y'])
        if y != self._mineral_y:
            self._mineral_y = y
            self._mineral_sides.clear()
        ids, tiles = project(rgb, s)
        if not len(ids):
            self.mineral_fallbacks += 1
            return faces(rgb, s)
        if not hasattr(self, '_mineral_model'):
            self._mineral_model, self._mineral_score = load_mineral()
        score = self._mineral_model(torch.from_numpy(tiles)).sigmoid().numpy()
        self.mineral_calls += 1
        votes = Counter()
        for ident, prob in zip(ids, score):
            side = divmod(int(ident), 2)
            if prob >= self._mineral_score and side not in self.ore_cut:
                # A lower block usually presents a larger patch, especially
                # in a descent shot. Let confidence outrank raw patch area.
                votes[side] = float(prob)
                self._mineral_sides.add(side)
                self.mineral_candidates += 1
        return votes

    def _ore_probe(self, s, side, upper, exploratory=False):
        if not exploratory and (side, upper) in self._mineral_sides:
            self.mineral_targets += 1
        return super()._ore_probe(s, side, upper, exploratory)

    def _ore_check(self, rgb, s):
        side, upper = self.ore_pending
        self.ore_pending = None
        if abs(_turn(90.*side, s['yaw'])) > 5:
            return
        self.ore_rechecks += 1
        if self.ore_followups >= 4 or s['coal'] or s['torch']:
            return
        direction = through_opening(rgb, s, side, upper)
        if direction is not None:
            self.ore_followups += 1
            return self._ore_bore(s, *direction, 49)
