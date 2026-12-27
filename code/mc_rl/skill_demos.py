"""Compressed 128x128 demonstration dataset with visual grounding targets and balanced sampling."""

from bisect import bisect_right
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mc_rl.macros import MACRO_INDEX, NUM_MACROS
from mc_rl.skill_model import BASE_VEC_DIM, POV_SIZE, SKILL_GROUPS, SkillMemory
from mc_rl.subgoals import survival_subgoal
from mc_rl.tasks import EXTENSION_TASKS, TASK_INDEX, TASKS


def _reroute_survive_shard(vec_arr, ticks_arr):
    """Rewrite survive_day task one-hot in-place using updated survival_subgoal."""
    n_core = len(TASKS)
    core_start = 42
    core_end = core_start + n_core
    ext_start = 58
    ext_end = ext_start + len(EXTENSION_TASKS)
    surv_idx = TASK_INDEX["survive_day"]
    mem = SkillMemory()
    max_meat = 0.0
    for t in range(len(vec_arr)):
        v = vec_arr[t]
        if v[core_start:core_end].argmax() != surv_idx or v[ext_start:ext_end].max() > 0.5:
            continue
        meat = float(v[BASE_VEC_DIM + 14] * 2.0)
        max_meat = max(max_meat, meat)
        in_shaft = bool(v[BASE_VEC_DIM + 23] >= 0.5)
        shaft_depth = float(v[BASE_VEC_DIM + 24] * 3.0)
        ticks_val = float(ticks_arr[t]) if ticks_arr is not None else float(v[11] * 24000.0)
        state_proxy = {
            "life": float(v[0] * 20.0),
            "food": float(v[1] * 20.0),
            "air": float(v[3] * 300.0),
            "sky": float(v[7]),
            "ticks": ticks_val,
            "sealed": float(v[12] * 4.0),
            "x": 0.0,
            "z": 0.0,
            "y": 64.0 - shaft_depth,
            "planks": float(v[BASE_VEC_DIM + 1] * 8.0),
            "stick": float(v[BASE_VEC_DIM + 2] * 4.0),
            "wooden_sword": 1.0 if v[BASE_VEC_DIM + 9] >= 0.5 else 0.0,
            "wooden_pickaxe": 1.0 if v[BASE_VEC_DIM + 10] >= 0.5 else 0.0,
            "meat": meat,
            "coal": float(v[BASE_VEC_DIM + 20] * 2.0),
            "torch": 1.0 if v[BASE_VEC_DIM + 21] >= 0.5 else 0.0,
        }
        mem.dig_anchor = (0.0, 64.0, 0.0) if in_shaft else None
        mem.shaft_depth = shaft_depth
        mem.ate_count = 1 if v[BASE_VEC_DIM + 18] >= 0.5 else 0
        mem.torch_placed = 1 if v[BASE_VEC_DIM + 22] >= 0.5 else 0
        mem.max_meat = max_meat
        goal = survival_subgoal(state_proxy, mem, tuned=True)
        g_idx = TASK_INDEX[goal]
        v[core_start:core_end] = 0.0
        v[ext_start:ext_end] = 0.0
        if g_idx < n_core:
            v[core_start + g_idx] = 1.0
        else:
            v[ext_start + (g_idx - n_core)] = 1.0


class SkillDemos:
    """Memory-efficient loader for JPEG-compressed 128x128 trajectories + visual aux labels."""

    def __init__(self, directories, holdout=False, reroute_survive_day=False):
        if isinstance(directories, (str, Path)):
            directories = [directories]
        self.shards = []
        starts = [0]
        shard_weights = []

        paths = []
        for d in directories:
            p = Path(d)
            if p.is_dir():
                paths.extend(sorted(p.glob("*.npz")))
            elif p.is_file() and p.suffix == ".npz":
                paths.append(p)

        for path in paths:
            meta_path = path.with_suffix(".json")
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            is_holdout = bool(meta.get("holdout", False))
            if is_holdout != bool(holdout):
                continue
            with np.load(path) as z:
                if "holdout" in z and bool(z["holdout"]) != bool(holdout):
                    continue
                n = len(z["labels"])
                if n == 0:
                    continue
                vec_arr = z["vec"].astype(np.float32)
                ticks_arr = z["ticks"].astype(np.float32) if "ticks" in z else None
                if reroute_survive_day and "survive" in path.name:
                    _reroute_survive_shard(vec_arr, ticks_arr)
                shard = {
                    "jpg": z["jpg"].copy(),
                    "offsets": z["offsets"].astype(np.int64),
                    "vec": vec_arr,
                    "mask": z["mask"].astype(bool),
                    "labels": z["labels"].astype(np.int64),
                    "ray": z["ray"].astype(np.int64) if "ray" in z else np.full(n, -1, dtype=np.int64),
                    "compass": z["compass"].astype(np.float32) if "compass" in z else np.zeros((n, 6), dtype=np.float32),
                    "has_aux": ("ray" in z and "compass" in z),
                }
            self.shards.append(shard)
            # Boost episodes that achieved advanced skills (meat/ate/coal/torch/cobble)
            summary = meta.get("summary", {})
            col = summary.get("collected", {})
            ev = summary.get("events", {})
            skill_Richness = 1.0
            if col.get("wooden_sword", 0) >= 1 and col.get("wooden_pickaxe", 0) >= 1:
                skill_Richness += 0.25
            if col.get("meat", 0) >= 1 or ev.get("ate", 0) >= 1:
                skill_Richness += 0.45
            if col.get("coal", 0) >= 1 or col.get("torch", 0) >= 1 or col.get("cobblestone", 0) >= 1:
                skill_Richness += 0.45
            w = skill_Richness * (max(n, 32) ** -0.25)
            shard_weights.append(np.full(n, w, dtype=np.float64))
            starts.append(starts[-1] + n)

        if not self.shards:
            raise ValueError(f"No demonstration shards found for holdout={holdout} in {directories}")

        self.starts = starts
        self.vec = np.concatenate([s["vec"] for s in self.shards], axis=0)
        self.mask = np.concatenate([s["mask"] for s in self.shards], axis=0)
        self.labels = np.concatenate([s["labels"] for s in self.shards], axis=0)
        self.ray = np.concatenate([s["ray"] for s in self.shards], axis=0)
        self.compass = np.concatenate([s["compass"] for s in self.shards], axis=0)
        self.has_aux = np.concatenate(
            [np.full(len(s["labels"]), s["has_aux"], dtype=bool) for s in self.shards],
            axis=0,
        )

        # Ensure every demonstration action is legal under its mask
        legal = self.mask[np.arange(len(self.labels)), self.labels]
        if not legal.all():
            bad = int((~legal).sum())
            raise ValueError(f"Found {bad} illegal demonstration labels!")

        # Inverse power-law class balancing so rare craft/hunt/eat/torch/mine actions get strong gradient
        counts = np.bincount(self.labels, minlength=NUM_MACROS).astype(np.float64)
        inv_freq = np.where(counts > 0, np.maximum(counts, 1.0) ** -0.38, 0.0)
        weights = inv_freq[self.labels] * np.concatenate(shard_weights)
        # Extra boost for critical skill transitions (craft, equip, eat, attack, dig_down, seal_above, torch)
        modes = np.asarray(SKILL_GROUPS, dtype=np.int64)[self.labels]
        weights *= np.where(np.isin(modes, [1, 2, 3]), 1.35, 1.0)
        rare_hi = np.array([MACRO_INDEX[m] for m in ("attack", "equip_sword", "equip_meat", "eat", "craft_torch", "place_torch")], dtype=np.int64)
        weights *= np.where(np.isin(self.labels, rare_hi), 1.60, 1.0)
        self.probability = weights / weights.sum()

    def __len__(self):
        return len(self.labels)

    def batch(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        frames = np.empty((len(ids), POV_SIZE, POV_SIZE, 3), dtype=np.uint8)
        for i, row in enumerate(ids):
            row = int(row)
            s_idx = bisect_right(self.starts, row) - 1
            shard = self.shards[s_idx]
            local = row - self.starts[s_idx]
            b0, b1 = int(shard["offsets"][local]), int(shard["offsets"][local + 1])
            buf = memoryview(shard["jpg"])[b0:b1]
            with Image.open(BytesIO(buf)) as img:
                arr = np.asarray(img, dtype=np.uint8)
                if arr.shape != (POV_SIZE, POV_SIZE, 3):
                    img_r = img.resize((POV_SIZE, POV_SIZE), Image.BILINEAR)
                    arr = np.asarray(img_r, dtype=np.uint8)
                frames[i] = arr
        return {
            "vec": self.vec[ids],
            "mask": self.mask[ids],
            "pov": frames,
            "labels": self.labels[ids],
            "ray": self.ray[ids],
            "compass": self.compass[ids],
            "has_aux": self.has_aux[ids],
        }
