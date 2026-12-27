"""Train a shaft-face classifier and benchmark against v9 votes on isolated worlds."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from horizon.mineral import MineralNet, project, wide_rays
from horizon.mineral_collect import BASE_SEED
from prospect.ore import dark_texels, faces
from quarry.controller import _distance


def wide_rule(rgb, s):
    """V9 dark-cluster voting with only the focal length changed."""
    points = dark_texels(rgb)
    if len(points) < 8:
        return []
    x, y, z = wide_rays(points, s['pitch'], s['yaw'])
    dist = np.array([_distance(s, i) for i in range(4)])[:, None]
    times = dist / np.maximum(np.array([z, -x, -z, x]), 1.e-5)
    side = np.argmin(times, axis=0)
    height = 1.62 + np.min(times, axis=0)*y
    valid = (height >= .03) & (height <= 1.97)
    ids = 2*side[valid] + (height[valid] >= 1.)
    return np.flatnonzero(np.bincount(ids) >= 8)


def scene_data(path, benchmark=False):
    with np.load(path, allow_pickle=False) as data:
        frames, poses, walls = (data[k] for k in ('frames', 'poses', 'walls'))
        sight = data['sight']
    n = len(frames)
    if n % 5 or np.any(walls.reshape(-1, 5, 4, 2) != walls[::5, None]):
        raise ValueError('Each five-view group must observe the same wall labels')
    # Every side-facing shot is aimed at a known upper block. Check both the
    # single center ray and repeated observations of blocks at adjacent levels.
    if (np.any(sight[:, 1].reshape(-1, 5)[:, 1:] != walls[::5, :, 1])
            or not np.allclose(np.diff(poses[::5, 3]), -1.)
            or np.any(walls[::5, :, 0][:-1] != walls[::5, :, 1][1:])):
        raise ValueError('Inconsistent wall supervision in ' + path.name)
    tiles, slots = [], []
    prior = np.zeros((n//5, 8, 2), dtype=bool)
    for i, (rgb, pose) in enumerate(zip(frames, poses)):
        s = dict(zip(('pitch', 'yaw', 'x', 'y', 'z'), pose))
        faces_seen, crops = project(rgb, s)
        tiles.extend(crops)
        slots.extend((i//5)*8 + faces_seen)
        if benchmark:
            for side, high in faces(rgb, s):
                prior[i//5, side*2+high, 0] = True
            prior[i//5, wide_rule(rgb, s), 1] = True
    return np.array(tiles), np.array(slots), (walls[::5].reshape(-1) == 6), prior.reshape(-1, 2)


def load(root, seeds, benchmark):
    tiles, slots, labels, baseline = [], [], [], []
    for seed in seeds:
        t, f, l, b = scene_data(root/f'{seed}.npz', benchmark)
        tiles.extend(t)
        slots.extend(f + len(labels))
        labels.extend(l)
        baseline.extend(b)
    return (torch.from_numpy(np.array(tiles)), np.array(slots),
            np.array(labels), np.array(baseline))


def score(pred, labels):
    tp, fp, fn = [int(v.sum()) for v in (pred & labels, pred & ~labels, ~pred & labels)]
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(1, tp+fp),
                recall=tp/max(1, tp+fn), false_positive_rate=fp/max(1, int((~labels).sum())),
                f05=5*tp/max(1, 5*tp+4*fp+fn))


@torch.no_grad()
def predict(model, split, device):
    model.eval()
    tiles, slots, labels, _ = split
    logits = torch.cat([model(t.to(device)) for t in tiles.split(256)]).cpu()
    out = np.zeros(len(labels))
    np.maximum.at(out, slots, logits.sigmoid().numpy())
    return out


def summary(split, pred, threshold):
    tiles, _, labels, prior = split
    return dict(patches=len(tiles), face_slots=len(labels), coal_slots=int(labels.sum()),
                cnn=score(pred >= threshold, labels), v9=score(prior[:, 0], labels),
                v9_wide=score(prior[:, 1], labels))


def unique_blocks(root, seeds):
    counts = dict(worlds=len(seeds), blocks=0, coal=0, ray_checks=0)
    for seed in seeds:
        with np.load(root/f'{seed}.npz', allow_pickle=False) as data:
            walls = data['walls'][::5]
        # Adjacent levels see the same physical block as a lower and an upper face.
        unique = np.concatenate([walls[:, :, 0], walls[:1, :, 1]], axis=0)
        counts['blocks'] += int(unique.size)
        counts['coal'] += int((unique == 6).sum())
        counts['ray_checks'] += 4*len(walls)
    return counts


def run(root, out, worlds, epochs, device, pilot):
    if worlds % 8 or worlds < 8 or worlds > 96:
        raise ValueError('Expected blocks of eight worlds outside the trial deck')
    all_seeds = list(range(BASE_SEED, BASE_SEED+worlds))
    train_ids = [s for s in all_seeds if (s-BASE_SEED)%8 < 6]
    dev_ids, test_ids = all_seeds[6::8], all_seeds[7::8]
    info = []
    for seed in all_seeds:
        if pilot and seed in test_ids:
            continue
        record = json.loads((root/f'{seed}.json').read_text())
        if record['seed'] != seed or record['levels'] < 1:
            raise ValueError('Mismatched or empty world')
        record.update(sha256=sha256((root/f'{seed}.npz').read_bytes()).hexdigest())
        info.append(record)
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(120912)
    if device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(.095)
    train = load(root, train_ids, False)
    dev = load(root, dev_ids, True)
    print('Training', len(train[0]), len(dev[0]), 'validation patches', flush=True)
    x, slots, labels, _ = train
    y = torch.tensor(labels[slots], dtype=torch.float32, device=device)
    x = x.to(device)
    model = MineralNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00008)
    report = dict(train_ids=train_ids, dev_ids=dev_ids, test_ids=[] if pilot else test_ids,
                  seed=120912, records=info, params=sum(p.numel() for p in model.parameters()),
                  training_patches=len(x), training_coal_patches=int(y.sum().item()),
                  train_blocks=unique_blocks(root, train_ids), dev_blocks=unique_blocks(root, dev_ids),
                  epochs=[], selection='dev F0.5 - 6*FPR, then precision, recall, proximity to 0.99, epoch')
    quality = None
    for epoch in range(1, epochs+1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        lr = opt.param_groups[0]['lr']
        for idx in torch.randperm(len(x), device=device).split(256):
            t = x[idx]
            if torch.rand(()) < .5:
                t = t.flip(2)
            if torch.rand(()) < .5:
                t = t.flip(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(t), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            opt.step()
            loss_sum += loss.detach()*len(idx)
        schedule.step()
        p = predict(model, dev, device)
        for threshold in (.95, .975, .99, .995, .999):
            s = score(p >= threshold, dev[2])
            # False openings risk flooding. Prefer a very low false-positive
            # rate over maximizing recall on this enriched training distribution.
            q = (s['f05'] - 6.*s['false_positive_rate'], s['precision'], s['recall'],
                 -abs(threshold-.99), epoch)
            if quality is None or q > quality:
                quality = q
                best = deepcopy(model.state_dict())
                report.update(chosen_epoch=epoch, threshold=threshold,
                              dev=summary(dev, p, threshold))
        report['epochs'].append(dict(epoch=epoch, loss=loss_sum.item()/len(x), lr=lr,
                                     dev_at_90=score(p>=.90, dev[2])))
        print('epoch', epoch, report['epochs'][-1], flush=True)
    model.load_state_dict(best)
    if not pilot:
        test = load(root, test_ids, True)
        report['test'] = summary(test, predict(model, test, device), report['threshold'])
        report['test_blocks'] = unique_blocks(root, test_ids)
    torch.save(dict(model=model.cpu().state_dict(), threshold=report['threshold']),
               out/'mineral.pt')
    report['model_sha256'] = sha256((out/'mineral.pt').read_bytes()).hexdigest()
    (out/'mineral.json').write_text(json.dumps(report, indent=2)+'\n')
    for k in ('dev', 'test', 'chosen_epoch', 'threshold', 'params'):
        print(k, report.get(k))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('shafts'))
    p.add_argument('--out', type=Path, default=Path('trained'))
    p.add_argument('--worlds', type=int, default=48)
    p.add_argument('--epochs', type=int, default=24)
    p.add_argument('--device', default='cuda')
    p.add_argument('--pilot', action='store_true', help='Leave held-out test files unopened')
    args = p.parse_args()
    run(**vars(args))
