"""Parallel 128x128 Full-Skill Teacher & DAgger trajectory collector with curated slicing & success filtering."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import time
import traceback

import numpy as np
from PIL import Image
import torch

from mc_rl.display import ensure_display
from mc_rl.macros import MACROS, MACRO_INDEX
from mc_rl.models import to_tensors
from mc_rl.skill_env import FullSkillExpert, SkillTaskEnv, extract_visual_aux
from mc_rl.skill_model import POV_SIZE, load_skill_checkpoint
from mc_rl.task_env import make_base_factory

PERTURB_MACROS = tuple(
    MACRO_INDEX[m] for m in ("turn_left", "turn_right", "look_up", "look_down", "forward_jump")
)


def _count_matching(out_dir: Path, task: str, holdout: bool) -> int:
    cnt = 0
    for jp in out_dir.glob(f"{task}_*.json"):
        if not jp.with_suffix(".npz").is_file():
            continue
        try:
            m = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if bool(m.get("holdout", False)) == bool(holdout):
            cnt += 1
    return cnt


def collect_case(env, case, out_dir, student=None, student_prob=0.0):
    seed = int(case["seed"])
    task = str(case["task"])
    limit = int(case.get("limit", 2200))
    max_ticks = int(case.get("max_ticks", 24000))
    perturb = float(case.get("perturb", 0.04))
    holdout = bool(case.get("holdout", False))
    require_success = bool(case.get("require_success", task in ("hunt", "torch", "eat")))

    rng = np.random.default_rng(seed + 17)
    env.expert.rng = np.random.default_rng(seed)
    obs = env.reset(task=task, seed=seed)

    jpg_frames = []
    vecs, masks, labels, rays, compasses, ticks_arr = [], [], [], [], [], []
    step_flags = []
    sneak_streak = 0
    sj_burn_streak = 0
    student_steps = 0
    torch_placed_idx = None
    ate_idx = None

    while len(labels) < limit and env.mem.ticks < max_ticks:
        state = env.state
        priv = env.priv
        label = env.expert_action()
        if label < 0 or not obs["mask"][label]:
            label = MACRO_INDEX["noop"]

        ray_lbl, comp_vec = extract_visual_aux(state, priv)

        keep = True
        if label == MACRO_INDEX["sneak"] and state["sealed"] >= 1 and state["sky"] < 0.5:
            sneak_streak += 1
            if sneak_streak > 4 and (sneak_streak % 12 != 0):
                keep = False
        else:
            sneak_streak = 0

        if label == MACRO_INDEX["sprint_jump"] and state["meat"] >= 1 and state["food"] >= 20.0:
            sj_burn_streak += 1
            if task == "survive_day" and sj_burn_streak > 2:
                keep = False
        else:
            sj_burn_streak = 0

        if keep:
            with BytesIO() as buf:
                Image.fromarray(obs["pov"]).save(buf, format="JPEG", quality=94, subsampling=0)
                jpg_frames.append(buf.getvalue())
            vecs.append(obs["vec"].copy())
            masks.append(obs["mask"].copy())
            labels.append(int(label))
            rays.append(int(ray_lbl))
            compasses.append(comp_vec)
            ticks_arr.append(int(env.mem.ticks))
            step_flags.append({
                "sword": state["wooden_sword"] >= 1,
                "pickaxe": state["wooden_pickaxe"] >= 1,
                "meat": state["meat"] >= 1,
                "low_food_meat": (state["meat"] >= 1 and state["food"] < 20.0),
                "torch_placed": env.tracker.events.get("torch_placed", 0) >= 1,
                "ate": env.tracker.events.get("ate", 0) >= 1,
            })

        tp_before = env.tracker.events.get("torch_placed", 0)
        ate_before = env.tracker.events.get("ate", 0)

        exec_action = int(label)
        in_critical = (
            state["sealed"] > 0
            or state["air"] < 285
            or MACROS[label].startswith(("craft_", "place_", "equip_", "eat", "seal_"))
        )
        if student is not None and not in_critical and rng.random() < student_prob:
            with torch.no_grad():
                batch = to_tensors({k: obs[k][None] for k in ("vec", "pov", "mask")}, "cpu")
                act_t, _, _ = student.act(batch, deterministic=False, temperature=0.6)
                cand = int(act_t.item())
                if obs["mask"][cand]:
                    exec_action = cand
                    student_steps += 1
        elif student is None and not in_critical and rng.random() < perturb:
            valid_p = [a for a in PERTURB_MACROS if obs["mask"][a]]
            if valid_p:
                exec_action = int(rng.choice(valid_p))

        obs, _rew, done, _info = env.step(exec_action)
        if env.tracker.events.get("torch_placed", 0) > tp_before and torch_placed_idx is None and keep:
            torch_placed_idx = len(labels) - 1
        if env.tracker.events.get("ate", 0) > ate_before and ate_idx is None and keep:
            ate_idx = len(labels) - 1
        if task == "hunt" and (env.tracker.collected["meat"] >= 1 or env.state["meat"] >= 1):
            break
        if task == "torch" and env.tracker.events.get("torch_placed", 0) >= 1 and env.state["wooden_pickaxe"] >= 1:
            break
        if task == "eat" and env.tracker.events.get("ate", 0) >= 1:
            break
        if done:
            break
        if (
            task == "survive_day"
            and not case.get("full_episode", False)
            and env.mem.ticks >= 14500
            and env.state["sealed"] >= 1
            and env.state["sky"] < 0.5
            and sneak_streak >= 24
        ):
            break

    ep_summary = env.episode_summary(env.state["alive"] < 0.5)
    col = ep_summary.get("collected", {})
    ev = ep_summary.get("events", {})
    stem = f"{task}_{seed}"

    # Verify task success & compute curated slice range
    n_raw = len(labels)
    start_idx, end_idx = 0, n_raw
    ok = True

    if task == "hunt":
        ok = (col.get("meat", 0) >= 1 or env.state["meat"] >= 1)
        sw = [i for i, sf in enumerate(step_flags) if sf["sword"]]
        if not ok or not sw:
            ok = False
        else:
            start_idx = sw[0]
            mt = [i for i in range(start_idx + 1, n_raw) if step_flags[i]["meat"]]
            end_idx = mt[0] if mt else n_raw
            ok = end_idx > start_idx

    elif task == "torch":
        ok = (ev.get("torch_placed", 0) >= 1 and (col.get("wooden_pickaxe", 0) >= 1 or env.state["wooden_pickaxe"] >= 1))
        pk = [i for i, sf in enumerate(step_flags) if sf["pickaxe"]]
        if not ok or not pk or torch_placed_idx is None:
            ok = False
        else:
            start_idx = pk[0]
            end_idx = torch_placed_idx + 1
            ok = end_idx > start_idx

    elif task == "eat":
        ok = ev.get("ate", 0) >= 1
        lf = [i for i, sf in enumerate(step_flags) if sf["low_food_meat"]]
        if not ok or not lf or ate_idx is None:
            ok = False
        else:
            start_idx = lf[0]
            end_idx = ate_idx + 1
            ok = end_idx > start_idx

    if require_success and not ok:
        (out_dir / f".failed_{stem}").write_text("failed\n", encoding="utf-8")
        print(
            f"[discard] {stem} ticks={env.mem.ticks} meat={col.get('meat',0):.0f} "
            f"ate={ev.get('ate',0)} lit={ev.get('torch_placed',0)}",
            flush=True,
        )
        return False

    kept_jpg = jpg_frames[start_idx:end_idx]
    jpg_bytes = bytearray()
    offsets = [0]
    for frame_b in kept_jpg:
        jpg_bytes.extend(frame_b)
        offsets.append(len(jpg_bytes))

    sl = slice(start_idx, end_idx)
    vecs_s = vecs[sl]
    masks_s = masks[sl]
    labels_s = labels[sl]
    rays_s = rays[sl]
    compasses_s = compasses[sl]
    ticks_s = ticks_arr[sl]

    if not labels_s:
        (out_dir / f".failed_{stem}").write_text("empty_slice\n", encoding="utf-8")
        return False

    npz_tmp = out_dir / f"{stem}.npz.tmp"
    with npz_tmp.open("wb") as f:
        np.savez(
            f,
            jpg=np.frombuffer(jpg_bytes, dtype=np.uint8),
            offsets=np.asarray(offsets, dtype=np.int64),
            vec=np.stack(vecs_s).astype(np.float32),
            mask=np.stack(masks_s).astype(bool),
            labels=np.asarray(labels_s, dtype=np.int64),
            ray=np.asarray(rays_s, dtype=np.int64),
            compass=np.stack(compasses_s).astype(np.float32),
            ticks=np.asarray(ticks_s, dtype=np.int32),
            seed=seed,
            holdout=holdout,
        )
    npz_tmp.replace(out_dir / f"{stem}.npz")

    meta = {
        **case,
        "pov_size": [POV_SIZE, POV_SIZE],
        "raw_samples": n_raw,
        "samples": len(labels_s),
        "slice_range": [start_idx, end_idx],
        "student_steps": student_steps,
        "ticks": int(env.mem.ticks),
        "summary": ep_summary,
    }
    json_tmp = out_dir / f"{stem}.json.tmp"
    json_tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    json_tmp.replace(out_dir / f"{stem}.json")
    print(
        f"[collect] {stem} n={len(labels_s)} (raw={n_raw}) ticks={env.mem.ticks} "
        f"log={col.get('log',0):.0f} sw={col.get('wooden_sword',0):.0f} pk={col.get('wooden_pickaxe',0):.0f} "
        f"meat={col.get('meat',0):.0f} ate={ev.get('ate',0)} cob={col.get('cobblestone',0):.0f} "
        f"coal={col.get('coal',0):.0f} torch={col.get('torch',0):.0f} lit={ev.get('torch_placed',0)}",
        flush=True,
    )
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="demos")
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--num-lanes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env", choices=("minerl", "mock"), default="minerl")
    parser.add_argument("--student", type=Path, default=None)
    parser.add_argument("--student-prob", type=float, default=0.0)
    parser.add_argument("--routed", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.env == "minerl":
        time.sleep(args.lane * 2.5)
        ensure_display(force_new=True)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    all_cases = manifest[args.split]
    targets = manifest.get(f"{args.split}_targets", {})
    my_cases = [c for idx, c in enumerate(all_cases) if idx % args.num_lanes == args.lane]
    args.out.mkdir(parents=True, exist_ok=True)

    student = None
    if args.student is not None:
        student, _ = load_skill_checkpoint(args.student, device="cpu")
        student.eval()

    teacher = FullSkillExpert(seed=3000 + args.lane, shelter_tick=8200 if args.routed else 10200)
    env = SkillTaskEnv(
        make_base_factory(args.env, privileged=True, action_repeat=8, resolution=(POV_SIZE, POV_SIZE)),
        action_repeat=8,
        expert=teacher,
        pov_size=POV_SIZE,
        skill_shaping=False, routed=args.routed,
    )
    try:
        for case in my_cases:
            task = str(case["task"])
            holdout = bool(case.get("holdout", False))
            tkey = f"{task}_{'holdout' if holdout else 'train'}"
            if tkey in targets and _count_matching(args.out, task, holdout) >= int(targets[tkey]):
                continue
            stem = f"{task}_{case['seed']}"
            if (args.out / f"{stem}.json").is_file() or (args.out / f".failed_{stem}").is_file():
                continue
            for attempt in range(3):
                try:
                    collect_case(env, case, args.out, student=student, student_prob=args.student_prob)
                    break
                except Exception:
                    traceback.print_exc()
                    try:
                        env.close()
                    except Exception:
                        pass
                    time.sleep(2.0 * (attempt + 1))
    finally:
        env.close()


if __name__ == "__main__":
    main()
