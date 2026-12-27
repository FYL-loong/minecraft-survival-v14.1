"""Cache Harvest observations and frozen logits in whole-world chunks."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import torch

from harvest.dataset import snapshot, batches
from horizon.policy import features, history, restore, N, TOKEN
from mc_rl.models import to_tensors
from mc_rl.skill_model import load_skill_checkpoint
from survive_day.constants import EVAL_SEEDS


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(obj, path):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def chunks(rows, hold):
    group = []
    n = 0
    for row in rows:
        if bool(row[0]) != hold or not row[1]:
            continue
        group.append(row)
        n += row[1]
        if n >= 16000:
            yield group
            group, n = [], 0
    if group:
        yield group


def decode(rounds, row):
    return list(batches(rounds, holdout=bool(row[0]), size=256, rows=[row]))


def stream(rounds, group):
    # Prefetch two worlds while retaining world and row order.
    with ThreadPoolExecutor(max_workers=2) as pool:
        queue = []
        for row in group:
            queue.append(pool.submit(decode, rounds, row))
            if len(queue) >= 3:
                yield from queue.pop(0).result()
        for item in queue:
            yield from item.result()


@torch.inference_mode()
def encode(base, group, rounds, device):
    tokens, labels, resets = [], [], []
    for b in stream(rounds, group):
        obs = to_tensors(b, device)
        tokens.append(features(base, obs).half().cpu())
        labels.append(torch.from_numpy(b["labels"]).long())
        resets.append(torch.from_numpy(b["reset"]))
    t, y, reset = map(torch.cat, (tokens, labels, resets))
    n = len(t)
    lengths = torch.tensor([r[1] for r in group])
    assert t.shape == (sum(r[1] for r in group), TOKEN)
    assert torch.isfinite(t).all() and reset[lengths.cumsum(0)-lengths].all()
    assert (t[torch.arange(n), -2*N+y] == 1).all()
    data = [json.loads(r[2]) for r in group]
    return dict(tokens=t, labels=y, reset=reset,
                new=torch.repeat_interleave(torch.tensor([m["source"]=="harvest" for m in data]), lengths),
                seeds=torch.repeat_interleave(torch.tensor([m["seed"] for m in data]), lengths))


@torch.inference_mode()
def predict(model, cache, device):
    t = cache["tokens"].to(device)
    ids = torch.arange(len(t), device=device)
    low = (ids * cache["reset"].to(device)).cummax(0).values
    out = []
    for idx in ids.split(256):
        logits, _ = model(history(t, low, idx))
        out.append(logits.masked_fill(logits < -1e6, 0.).half().cpu())
    result = torch.cat(out)
    assert torch.isfinite(result).all()
    return result


def main(a):
    torch.set_num_threads(a.threads)
    start = time.monotonic()
    rows = snapshot()
    manifest = json.loads(Path("run/manifest.json").read_text())
    assert sorted(manifest, key=lambda r:r["seed"]) == [json.loads(r[2]) for r in rows]
    ids = {r["seed"] for r in manifest}
    assert len(ids) == len(rows) and ids.isdisjoint(EVAL_SEEDS)
    complete = json.loads(Path("run/complete.json").read_text())
    audit = json.loads((a.out/"audit.json").read_text())
    for i, name in enumerate(("train","validation")):
        assert sum(r[1] for r in rows if r[0]==i) == complete[name] == audit[name]
    cache = a.out/"cache"
    cache.mkdir(exist_ok=True)
    key = {p.name:digest(p) for p in [a.weights/"temporal.pt", a.weights/"expedition.pt",
           Path("run/manifest.json"), Path("run/index.sqlite3"), Path("harvest/dataset.py"), Path(__file__)]}
    if a.stage == "tokens":
        model = load_skill_checkpoint(a.weights/"expedition.pt",device=a.device)[0].eval()
    else:
        model = restore(a.weights/"temporal.pt", device=a.device)
    print(time.ctime(), a.stage, a.device, a.threads, key)
    done = total = 0
    for hold, name in [(True,"validation"),(False,"train")]:
        info = []
        for i, group in enumerate(chunks(rows, hold)):
            stem = f"{name}-{i:03d}"
            p = cache/f"{stem}-tokens.pt"
            path = cache/f"{stem}-{a.stage}.pt"
            size = sum(row[1] for row in group)
            total += size
            if not path.exists():
                if a.stage=="tokens":
                    data = encode(model, group, a.rounds, a.device)
                else:
                    deadline = time.monotonic()+1800
                    while not p.exists():
                        if time.monotonic()>deadline:
                            raise TimeoutError(p)
                        time.sleep(2)
                    b = read(p)
                    assert b["key"] == key and b["id"] == stem
                    data = dict(prior=predict(model, b, a.device))
                save(dict(data, key=key, id=stem), path)
                done += size
            obj = read(path)
            assert obj["key"] == key and obj["id"] == stem
            assert len(obj.get("tokens",obj.get("prior"))) == size
            info.append(dict(path=path.name,n=size,sha256=digest(path)))
            elapsed = time.monotonic()-start
            print(time.ctime(),stem,total,"rows",round(elapsed,2),"s",round(done/elapsed,2),"/s")
        tmp = cache/f"{name}-{a.stage}.tmp"
        tmp.write_text(json.dumps(info,indent=2))
        tmp.replace(tmp.with_suffix(".json"))
    print("complete",total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tokens","prior"])
    parser.add_argument("rounds", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    main(parser.parse_args())

