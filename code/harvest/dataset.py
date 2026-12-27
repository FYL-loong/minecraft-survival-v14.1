"""Stream selected trajectories, resetting history on every filtered gap."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .index import DB, jpeg_keys, save


def snapshot():
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        return conn.execute(
            "SELECT hold,n,summary,ids,keys FROM worlds ORDER BY seed"
        ).fetchall()


def shard(rounds, row, verify=False):
    hold, n, summary, indices, keys = row
    meta = json.loads(summary)
    path = (Path("data") if meta["source"] == "harvest" else Path(rounds)) / meta[
        "path"
    ]
    assert bool(hold) == meta["holdout"] and n == meta["kept"]
    ids = np.frombuffer(indices, dtype="<i4")
    assert len(ids) == n and np.all(np.diff(ids) > 0)
    if verify and sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("changed trajectory: " + str(path))
    with np.load(path, allow_pickle=False) as z:
        labels = z["labels"]
        assert len(labels) == meta["samples"] and np.all(
            (ids >= 0) & (ids < len(labels))
        )
        if verify:
            sig = list(jpeg_keys(z, labels))
            assert b"".join(sig[i] for i in ids) == keys
        vec = z["vec"].astype(np.float32)
        if meta["source"] != "harvest" and "survive" in path.name:
            from mc_rl.skill_demos import _reroute_survive_shard

            _reroute_survive_shard(vec, z.get("ticks", None))
        resets = np.ones(n, dtype=bool)
        resets[1:] = np.diff(ids) != 1
        if "reset" in z:
            resets |= z["reset"][ids].astype(bool)
        mask = z["mask"][ids].astype(bool)
        labels = labels[ids].astype(np.int16)
        assert np.all(mask[np.arange(n), labels])
        data = z["jpg"]
        offsets = z["offsets"]
        pieces = [data[offsets[i] : offsets[i + 1]] for i in ids]
        ends = np.cumsum([0] + [len(p) for p in pieces], dtype=np.int64)
        return {
            "jpg": np.concatenate(pieces) if pieces else data[:0],
            "offsets": ends,
            "vec": vec[ids],
            "mask": mask,
            "labels": labels,
            "reset": resets,
        }


def batches(rounds, holdout=False, size=128, rows=None):
    """Only standard observations, labels and sequence boundaries leave this reader."""
    if size < 1:
        raise ValueError("size must be positive")
    for row in snapshot() if rows is None else rows:
        if bool(row[0]) != holdout or not row[1]:
            continue
        data = shard(rounds, row)
        offsets = data["offsets"]
        for start in range(0, row[1], size):
            stop = min(start + size, row[1])
            batch = {k: data[k][start:stop] for k in ("vec", "mask", "labels", "reset")}
            pixels = []
            for i in range(start, stop):
                with Image.open(
                    BytesIO(data["jpg"][offsets[i] : offsets[i + 1]])
                ) as pic:
                    if pic.size != (128, 128):
                        raise ValueError(pic.size)
                    pixels.append(np.asarray(pic.convert("RGB")))
            yield dict(pov=np.stack(pixels), **batch)


def audit(rounds, rows):
    totals = Counter()
    seen = set()
    for row in rows:
        data = shard(rounds, row, verify=True)
        pool = "validation" if row[0] else "train"
        keys = row[-1]
        assert len(keys) == 16 * row[1]
        seen.update(keys[j : j + 16] for j in range(0, len(keys), 16))
        totals[pool] += row[1]
        totals[pool + "_segments"] += int(data["reset"].sum())
        with BytesIO() as buf:
            np.savez(buf, **data)
            totals[pool + "_npz_bytes"] += buf.tell()
    assert totals["train"] + totals["validation"] == len(seen)
    totals["worlds"] = len(rows)
    return dict(totals)


if __name__ == "__main__":
    import sys

    result = audit(Path(sys.argv[1]), snapshot())
    print(result)
    save(Path("run/audit.json"), result)
