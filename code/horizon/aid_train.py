"""Train the surface recovery forecaster from recorded trajectories only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from horizon.aid import (AidNet, features, AIR, FIELDS, FORMAT, HISTORY, HP, T, X,
                         Y, YAW, Z)
from mc_rl.features import core_vector_size
from mc_rl.macros import MACROS

# The policy does not import this script. Only positive, non-holdout demonstration
# files from the approved data directories enter, never evaluation replays.
PROTECTED = {
    11, 23, 47, 83, 149, 211, 307, 401, 503, 607,
    1535679306, 1638608031, 1421431257, 1559148570, 2046525760, 1418124512,
    2029258611, 1411340778, 1869220621, 2046317160, 1718422971, 1465944896,
    1918760750, 626789664, 341271589, 341133130, 304113028, 1215583975,
    1708550875, 343031136, 1360918783, 224864351, 1690014110, 993395041,
    842256034, 1955247059, 224478440, 1838681594, 671221938, 827137662,
    1045606164, 1276693798, 9677, 442683542,
    1751912103, 1213995935, 1654172456, 1522563109, 1564959603, 1708378458,
    1741766873, 1286474738, 1844317325, 1318461875, 1855586541, 1830287955,
    1025387052, 973394507, 920776474, 930864181, 946091474, 909961083,
}
WALK = ('forward', 'forward_jump', 'sprint_jump', 'back')
PAUSE = ('noop', 'sneak', 'turn_left', 'turn_right', 'turn_left_big',
         'turn_right_big', 'look_level', 'look_up', 'look_down')


def unpack_bank(z):
    # The next vector's history gives the action actually executed, including
    # perturbations. Teacher labels need not be the actions that were taken.
    v = z['vec']
    core = core_vector_size()
    if v.shape[1] != 100 or core != 52:
        raise ValueError('Expected v1.2.0 vectors')
    yaw = np.arctan2(v[:, 16], v[:, 17])
    home = yaw + np.arctan2(v[:, core], v[:, core+1])
    distance = v[:, 10] * 32
    h = np.stack((z['ticks'], np.sin(home)*distance, v[:, 9]*8,
                  -np.cos(home)*distance, v[:, 0]*20, v[:, 1]*20,
                  v[:, 3]*300, v[:, 6]*15, v[:, 7], np.rad2deg(yaw), v[:, 2]*20), 1)
    valid = (v[:, 10] < 3.99) & (np.abs(v[:, 9]) < 3.99)
    actions = [MACROS[int(i)] if 0 <= i < len(MACROS) else '' for i in v[:, -1]]
    return h, np.asarray(actions), valid, v[:, 12] > 0


def unpack_field(meta):
    rows = meta['trace']
    h = np.asarray([[r[k] for k in FIELDS] for r in rows], dtype=np.float32)
    h[np.asarray([not r['alive'] for r in rows]), HP] = 0.
    # Field exploration overlays a turn on a moving stride. Its intended path
    # cannot be represented by either a straight candidate or a stationary pause.
    actions = np.asarray(['' if r['goal'] == 'turn' else r['macro'] for r in rows])
    return (h, actions, np.ones(len(h), bool),
            np.asarray([bool(r.get('sealed', False)) for r in rows]))


def make_examples(h, actions, valid, sealed):
    n = len(h)
    t = h[:, T]
    if np.any(np.diff(t) <= 0):
        raise ValueError('Unordered decision times')
    # Drop gaps from compressed waiting stretches and ambiguous timestamps.
    i = np.flatnonzero((h[:-1, HP] > .01) & (h[:-1, AIR] >= 299) & ~sealed[:-1]
                       & np.isin(actions[1:], WALK + PAUSE) & (np.diff(t) <= 16))
    j = np.minimum(np.searchsorted(t, t[i]+48), n-1)
    span = t[j]-t[i]
    use = ((span >= 48) | (h[j, HP] == 0)) & (span <= 64) & (j-i <= 10)
    i, j = i[use], j[use]
    slots = np.maximum(0, i[:, None]+np.arange(1-HISTORY, 1))
    future = np.minimum(j[:, None], i[:, None]+np.arange(1, 11))
    use = valid[slots].all(1) & valid[future].all(1)
    i, j, slots, future = i[use], j[use], slots[use], future[use]
    a = actions[i+1]
    moving = np.isin(a, WALK)
    yaw = h[i, YAW] + np.float32(180.)*(a == 'back')
    x = features(h[slots], yaw, moving)
    # Targets use FUTURE observations, never features. Evaluate outcomes under
    # the recorded continuation, not counterfactual outcomes of unknown paths.
    hp = h[i, HP]
    injured = hp < 19.95
    danger = ((h[future, HP].min(1) < hp-.5)
              | (h[future, Y].min(1) < h[i, Y]-2.8)
              | (h[future, AIR].min(1) < 298))
    healed = (~danger) & injured & (h[j, HP] >= np.minimum(19.95, hp+1.))
    delta = h[i+1] - h[i]
    advance = delta[:, Z]*np.cos(np.deg2rad(yaw)) - delta[:, X]*np.sin(np.deg2rad(yaw))
    progress = (advance > .55) & (delta[:, Y] > -1.55) & (delta[:, HP] > -.5)
    y = np.stack((danger, healed, progress, injured, moving), 1).astype(np.float32)
    return x, y


def load(bank, field=None, teachers=None):
    chunks = []
    manifest = []
    seen = set()
    totals = Counter()
    for source, path in [('bank', bank), ('teachers', teachers), ('field', field)]:
        if path is None:
            continue
        files = sorted(path.glob('*.npz'))
        if not files:
            raise ValueError('No data for '+source)
        for p in files:
            with np.load(p, allow_pickle=False) as z:
                if source == 'field':
                    meta = json.loads(z['meta'].item())
                    seed = int(meta['seed'])
                    if not 750001000 <= seed < 750001048 or meta['source'] != 'field-script':
                        raise ValueError('Unexpected field source')
                    val = seed >= 750001040
                    if val != meta['holdout']:
                        raise ValueError('Bad field split')
                    trial = unpack_field(meta)
                else:
                    if bool(z['holdout'].item()):
                        continue
                    seed = int(z['seed'].item())
                    val = seed % 5 == 0
                    trial = unpack_bank(z)
            if seed in PROTECTED or seed in seen:
                raise ValueError('Overlapping seed '+str(seed))
            seen.add(seed)
            x, y = make_examples(*trial)
            group = source + ('_validation' if val else '_train')
            raw = len(trial[0])
            totals[group+'_raw'] += raw
            totals[group+'_windows'] += len(y)
            totals[group+'_worlds'] += 1
            manifest.append(dict(group=group, file=p.name, seed=seed, raw=raw,
                                 windows=len(y), hurt=int(y[:, 3].sum()),
                                 source_hash=sha256(trial[0].tobytes()+trial[1].tobytes()).hexdigest()))
            if len(y):
                chunks.append((x, y, group))
    if field is not None and set(range(750001000,750001048))-seen:
        raise ValueError('Incomplete field trajectories')
    return chunks, manifest, totals


def subset(chunks, predicate):
    pair = [(x,y) for x,y,g in chunks if predicate(g)]
    return [torch.from_numpy(np.concatenate(a)) for a in zip(*pair)]


def score(y, p):
    """AUROC with tied predictions assigned the mean rank."""
    n, k = len(y), int(y.sum())
    auc = None
    if n > k > 0:
        _, inv, counts = np.unique(p, return_counts=True, return_inverse=True)
        rank = np.cumsum(counts) - (counts-1)/2
        auc = float((rank[inv][y > 0].sum() - k*(k+1)/2) / (k*(n-k)))
    return dict(windows=n, positives=k, auc=auc,
                brier=float(np.mean((y-p)**2)) if n else None)


def metrics(model, x, y):
    with torch.no_grad():
        p = model(x).sigmoid().numpy()
    y = y.numpy()
    hurt, walk = (y[:, k] > 0 for k in (3, 4))
    return dict(danger=score(y[:, 0], p[:, 0]),
                hurt_danger=score(y[hurt, 0], p[hurt, 0]),
                hurt_recovery=score(y[hurt, 1], p[hurt, 1]),
                moving_progress=score(y[walk, 2], p[walk, 2]))


def current_only(x):
    """Ablate history while preserving current vitals and the proposed action."""
    baseline = x[:, -1:, :].expand_as(x).clone()
    baseline[:, :, :5] = 0  # age, along, lateral, height difference, fall
    baseline[:, :, 6] = 0   # HP change
    return baseline


def train(chunks, epochs=12, seed=12012):
    torch.manual_seed(seed)
    x, y = subset(chunks, lambda g: g.endswith('_train'))
    model = AidNet()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    logs = []
    support = y[:, 3].mean().clamp(min=.002)
    # Keep clean logits for probabilities. Exposure weighting depends solely
    # on pre-action HP, not whether a future event happened.
    weights = torch.stack((1.+4.*y[:, 3], y[:, 3]/support, y[:, 4]), 1)
    for epoch in range(epochs):
        model.train()
        losses = 0.
        for ids in torch.randperm(len(y)).split(1024):
            loss = bce(model(x[ids]), y[ids, :3], weight=weights[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            losses += float(loss)*len(ids)
        logs.append(round(losses/len(y), 6))
    model.eval()
    report = dict(seed=seed, epochs=epochs, losses=logs,
                  parameters=sum(p.numel() for p in model.parameters()))
    for group in sorted(set(g for _,_,g in chunks)):
        xx, yy = subset(chunks, lambda g: g == group)
        report[group] = metrics(model, xx, yy)
        if group.endswith('_validation'):
            report[group+'_current_only'] = metrics(model, current_only(xx), yy)
    return model, report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--field', type=Path)
    parser.add_argument('--teachers', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    samples, files, totals = load(args.bank, args.field, args.teachers)
    print(totals, flush=True)
    model, report = train(samples)
    args.out.mkdir(parents=True, exist_ok=True)
    ck = args.out/'aid.pt'
    torch.save(dict(format=FORMAT, model=model.state_dict()), ck)
    report.update(files=files, counts=dict(totals),
                  weights_sha256=sha256(ck.read_bytes()).hexdigest())
    (args.out/'aid_report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('files','counts')}))
