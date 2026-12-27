"""Atomic per-world indices. No sampling repeats, augmentation or held-out rows in the counter."""

import json
import os
import sqlite3
from collections import Counter
from hashlib import blake2b, sha256
from pathlib import Path

import numpy as np

from mc_rl.macros import MACROS
from survive_day.constants import EVAL_SEEDS

from .deck import FIRST

ROOT = Path("run")
DB = ROOT / "index.sqlite3"
TARGET = 1_000_000


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    os.replace(tmp, path)


def connect():
    db = sqlite3.connect(DB, timeout=120)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "CREATE TABLE IF NOT EXISTS worlds(seed INTEGER PRIMARY KEY, hold INTEGER, n INTEGER, summary TEXT, ids BLOB, keys BLOB)"
    )
    return db


def known(db):
    seen = set()
    for (keys,) in db.execute("SELECT keys FROM worlds"):
        seen.update(keys[i : i + 16] for i in range(0, len(keys), 16))
    return seen


def jpeg_keys(z, labels):
    offsets = z["offsets"]
    data = memoryview(z["jpg"])
    assert (
        len(offsets) == len(labels) + 1 and offsets[0] == 0 and offsets[-1] == len(data)
    )
    assert np.all(np.diff(offsets) > 0)
    for j, y in enumerate(labels):
        pic = data[offsets[j] : offsets[j + 1]]
        assert pic[:2] == b"\xff\xd8" and pic[-2:] == b"\xff\xd9"
        sig = blake2b(pic, digest_size=16)
        sig.update(bytes([int(y)]))
        yield sig.digest()


def commit(db, seen, path, meta, flags=None):
    seed = meta["seed"]
    assert seed not in EVAL_SEEDS
    if db.execute("SELECT 1 FROM worlds WHERE seed=?", (seed,)).fetchone():
        return
    with np.load(path, allow_pickle=False) as z:
        labels = z["labels"]
        n = len(labels)
        mask = z["mask"]
        assert n > 0 and n == meta["samples"] and mask.shape == (n, len(MACROS))
        assert (labels >= 0).all() and (labels < len(MACROS)).all()
        vec = z["vec"]
        assert vec.shape == (n, 100) and np.isfinite(vec).all()
        if flags is None:
            assert int(z["seed"]) == seed and bool(z["holdout"]) == meta["holdout"]
            flags = [""] * n
        assert len(flags) == n
        keep = []
        keys = []
        rejected = Counter()
        accepted = Counter()
        local = set()
        for i, key in enumerate(jpeg_keys(z, labels)):
            act = MACROS[labels[i]]
            reason = flags[i]
            if not mask[i, labels[i]] or act == "noop":
                reason = "illegal_or_noop"
            if not reason and (key in seen or key in local):
                reason = "same_jpeg_action"
            if reason:
                rejected[reason] += 1
                continue
            accepted[act] += 1
            keep.append(i)
            keys.append(key)
            local.add(key)
    meta.update(
        kept=len(keep),
        removed=dict(rejected),
        actions=dict(accepted),
        bytes=path.stat().st_size,
    )
    assert sum(rejected.values()) + len(keep) == n
    with db:
        db.execute(
            "INSERT INTO worlds VALUES(?,?,?,?,?,?)",
            (
                seed,
                int(meta["holdout"]),
                len(keep),
                json.dumps(meta, allow_nan=False),
                np.array(keep, dtype="<i4").tobytes(),
                b"".join(keys),
            ),
        )
    seen.update(local)
    return meta


def legacy(rounds):
    db = connect()
    h = rounds / "dapg-horizon-20261212"
    a = rounds / "dapg-atlas-20261217"
    b = rounds / "dapg-expedition-20261212"
    files = []
    for source, d in [("base", h), ("fresh", h), ("new", a)]:
        rows = json.loads((d / "training" / source / "manifest.json").read_text())
        for r in rows:
            f = (
                b / "training" / r["source"] if source == "base" else d / "data/clean"
            ) / r["file"]
            files.append((f, r, source))
    assert len(files) == len({r["seed"] for f, r, s in files}) == 513
    assert sum(r["samples"] for f, r, s in files if not r["holdout"]) == 272968
    seen = known(db)
    for f, r, source in sorted(files, key=lambda x: not x[1]["holdout"]):
        key = r["seed"]
        assert not FIRST <= key < FIRST + 24000
        if db.execute("SELECT 1 FROM worlds WHERE seed=?", (key,)).fetchone():
            continue
        digest = sha256(f.read_bytes()).hexdigest()
        if digest != r.get("cleaned", r["sha256"]):
            raise ValueError(str(f))
        meta = {
            "seed": key,
            "holdout": r["holdout"],
            "task": r["task"],
            "samples": r["samples"],
            "source": source,
            "path": str(f.relative_to(rounds)),
            "sha256": digest,
        }
        commit(db, seen, f, meta)
    assert db.execute("SELECT COUNT(*) FROM worlds").fetchone()[0] == 513
    counts = list(db.execute("SELECT hold,SUM(n) FROM worlds GROUP BY hold"))
    save(ROOT / "legacy.json", {"counts": counts})
    print(counts)


if __name__ == "__main__":
    import sys

    legacy(Path(sys.argv[1]))
