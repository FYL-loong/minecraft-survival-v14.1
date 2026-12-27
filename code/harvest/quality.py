"""Closed-loop teacher audit. Future states determine inclusion, never policy inputs."""

import json
import math
from collections import Counter
from hashlib import sha256

import numpy as np

from mc_rl.macros import MACROS

from .deck import FIRST, case
from .index import commit

WALK = {"forward", "forward_jump", "sprint_jump", "back"}
GAIN = {
    "craft_planks": "planks",
    "craft_stick": "stick",
    "craft_table": "crafting_table",
    "craft_pickaxe": "wooden_pickaxe",
    "craft_sword": "wooden_sword",
    "craft_torch": "torch",
    "equip_pickaxe": "holding_pick",
    "equip_meat": "holding_meat",
    "equip_sword": "holding_sword",
}
SPEND = {"place_table": "crafting_table", "place_torch": "torch"}


def classify(rows, acts, rays, dist, prey, overrides):
    flags = []
    evidence = Counter()
    n = len(acts)
    spin = 0
    jam = injury = -100
    source = None

    def dx(a, b):
        return math.hypot(b["x"] - a["x"], b["z"] - a["z"])

    for i, name in enumerate(acts):
        a, b = rows[i : i + 2]
        seq = rows[i + 1 : i + 6]
        moved = dx(a, b)
        why = ""
        if b["life"] < a["life"] - 0.5:
            injury = i
            evidence["injury_events"] += 1
        if name in WALK and moved < 0.19 and a["air"] >= 299:
            jam = i
            source = a
            evidence["blocked_moves"] += 1
        if (
            i - jam <= 6
            and dx(source, b) >= 1.5
            and b["life"] >= source["life"]
            and b["air"] >= 299
        ):
            evidence["left_blockage"] += 1
            jam = -100
        if (
            0 < i - injury <= 12
            and b["life"] >= rows[injury + 1]["life"] + 1.9
            and dx(rows[injury + 1], b) > 2
        ):
            evidence["moved_and_healed"] += 1
            injury = -100
        if b["meat"] > a["meat"]:
            evidence["pickup"] += 1
        if b["coal"] > a["coal"]:
            evidence["coal"] += 1
        if a["food"] < 20 and a["meat"] > 0:
            evidence["can_eat"] += 1
        if prey[i]:
            evidence["prey_nearby"] += 1
        if (
            name == "eat"
            and a["holding_meat"]
            and b["meat"] < a["meat"]
            and b["food"] > a["food"]
        ):
            evidence["ate_confirmed"] += 1
        if name == "place_torch" and b["torch"] < a["torch"]:
            evidence["placed_consumed"] += 1
        if name == "craft_torch" and b["torch"] > a["torch"]:
            evidence["crafted_torch"] += 1
        if (
            name == "attack"
            and rays[i] in ("Pig", "Cow", "Chicken", "Sheep", "Rabbit")
            and dist[i] <= 3.25
        ):
            evidence["aimed_attack"] += 1
        spin = spin + 1 if name.startswith(("turn_", "look_")) else 0
        if not b["alive"] or b["life"] <= 0:
            why = "death"
        elif b["ticks"] <= a["ticks"]:
            why = "no_time"
        elif overrides[i]:
            why = "fallback"
        elif b["life"] < a["life"] - 0.5 or a["y"] - b["y"] > 3.1:
            why = "unsafe"
        elif name in WALK:
            if moved < 0.19 and b["air"] <= a["air"] and b["y"] <= a["y"] + 0.5:
                why = "blocked"
            elif a["air"] >= 299 and b["air"] < 290:
                why = "flood"
            elif (
                i >= 5
                and max(dx(a, r) for r in rows[i - 5 : i]) < 1.0
                and dx(a, b) < 0.55
            ):
                why = "trapped"
        elif name.startswith(("turn_", "look_")):
            delta = (
                abs((b["yaw"] - a["yaw"] + 180) % 360 - 180)
                if name.startswith("turn_")
                else abs(a["pitch"] - b["pitch"])
            )
            if delta < 2:
                why = "no_rotation"
            elif spin > 3:
                why = "spin"
            elif not any(
                dx(a, x) > 0.55
                or x["log"] > a["log"]
                or x["meat"] > a["meat"]
                or x["coal"] > a["coal"]
                or x["cobblestone"] > a["cobblestone"]
                or x["crafting_table"] != a["crafting_table"]
                for x in seq
            ):
                why = "turn_no_progress"
        elif name in GAIN:
            if b[GAIN[name]] <= a[GAIN[name]]:
                why = "no_gain"
        elif name in SPEND:
            if b[SPEND[name]] >= a[SPEND[name]]:
                why = "no_spend"
        elif name == "eat":
            if not (
                a["holding_meat"] and b["meat"] < a["meat"] and b["food"] > a["food"]
            ):
                why = "no_meal"
        elif name == "attack":
            if (
                rays[i] not in ("Pig", "Cow", "Chicken", "Sheep", "Rabbit")
                or dist[i] > 3.25
            ):
                why = "miss"
        elif name == "dig_down":
            if not a["holding_pick"] or a["y"] - b["y"] < 0.6 or b["air"] < 299:
                why = "bad_dig"
        elif name == "chop":
            if not any(
                x[k] > a[k] for k in ("log", "coal", "cobblestone") for x in seq[:3]
            ):
                why = "unconfirmed_chop"
        else:
            why = "other"
        flags.append(why)
    # Thin long stretches of exploration with no subsequent objective progress.
    last = -1
    poses = Counter()
    for i in reversed(range(n)):
        name = acts[i]
        a = rows[i]
        if (
            not flags[i]
            and name not in WALK
            and not name.startswith(("turn_", "look_"))
        ):
            last = i
        if flags[i] or not (name in WALK or name.startswith(("turn_", "look_"))):
            continue
        pose = (
            round(a["x"]),
            round(a["y"]),
            round(a["z"]),
            round(a["yaw"] / 15) % 24,
            round(a["pitch"] / 15),
            name,
        )
        poses[pose] += 1
        if poses[pose] > 2:
            flags[i] = "revisited"
        elif (
            (last < 0 or last - i > 96)
            and i % 3 != 0
            and not a["meat"]
            and a["air"] >= 299
            and a["life"] >= 18
        ):
            flags[i] = "unguided"
    return flags, dict(evidence)


def inspect(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["meta"].item())
        seed = meta["seed"]
        job = case(seed - FIRST)
        assert int(path.stem) == job["seed"] == seed and job["hold"] == meta["holdout"]
        assert meta["task"] == job["role"] and meta["limit"] == job["limit"]
        fields = meta["fields"]
        s = z["states"]
        n = meta["samples"]
        assert s.shape == (n + 1, len(fields)) and np.isfinite(s).all()
        assert s[0, 0] == 0 and s[-1, 0] == meta["ticks"]
        assert all(
            len(z[k]) == n
            for k in ["labels", "before_override", "goals", "aimed", "distance", "prey"]
        )
        rows = [dict(zip(fields, x)) for x in s]
        labels = z["labels"]
        assert (labels >= 0).all() and (labels < len(MACROS)).all()
        acts = [MACROS[y] for y in labels]
        flags, stats = classify(
            rows,
            acts,
            z["aimed"],
            z["distance"],
            z["prey"],
            z["before_override"] != labels,
        )
        assert stats.get("ate_confirmed", 0) <= meta["events"].get("ate", 0)
        assert stats.get("placed_consumed", 0) == meta["events"].get("torch_placed", 0)
    meta.pop("fields")
    meta.update(
        evidence=stats,
        source="harvest",
        path=path.name,
        sha256=sha256(path.read_bytes()).hexdigest(),
    )
    return meta, flags


def include(db, seen, path):
    meta, flags = inspect(path)
    return commit(db, seen, path, meta, flags)
