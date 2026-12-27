"""Full-Skill Online DAPG (PPO + GAE + Visual-Grounded Demo Replay) on GPU + Parallel MineRL."""

import argparse
from collections import defaultdict, deque
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from fit_fullskills import compute_bc_aux_loss
from mc_rl.models import to_tensors
from mc_rl.ppo import RunningStd, compute_gae, ppo_loss
from mc_rl.render import save_replay
from mc_rl.skill_demos import SkillDemos
from mc_rl.skill_model import BASE_VEC_DIM, POV_SIZE, load_skill_checkpoint, save_skill_checkpoint
from mc_rl.skill_vec import CrossSubprocVecEnv
from mc_rl.task_env import as_batch
from mc_rl.macros import MACRO_INDEX
from mc_rl.tasks import TASK_INDEX
from survive_day.constants import DAY_COMPLETION_STEPS, EVAL_SEEDS


def _parse_task_probs(spec):
    out = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split(":", 1)
        out[k.strip()] = float(v)
    if not out:
        raise ValueError("Empty --task-probs")
    return out


def _is_handoff_ready(task_name, obs_dict, live_handoff):
    if not live_handoff or task_name not in ("torch", "hunt", "eat"):
        return True
    vec = obs_dict["vec"]
    if task_name == "torch":
        return bool(vec[BASE_VEC_DIM + 10] >= 0.5)
    if task_name == "hunt":
        return bool(vec[BASE_VEC_DIM + 9] >= 0.5)
    if task_name == "eat":
        return bool(vec[BASE_VEC_DIM + 9] >= 0.5 or vec[BASE_VEC_DIM + 14] > 0.0)  # sword or meat ready
    return True


def _override_task_in_vec(vec_np, model, task_name="survive_day"):
    out = vec_np.copy()
    n_core = model.core_end - model.core_start
    idx = TASK_INDEX[task_name]
    out[:, model.core_start:model.core_end] = 0.0
    out[:, model.ext_start:model.ext_end] = 0.0
    if idx < n_core:
        out[:, model.core_start + idx] = 1.0
    else:
        out[:, model.ext_start + (idx - n_core)] = 1.0
    return out


def episode_skill_composite_score(ep):
    """Score a survive_day episode on BOTH survival (50 pts) and 6.2 skills (50 pts)."""
    survived = ep.get("survival_steps", 0) >= DAY_COMPLETION_STEPS and not ep.get("died", False)
    pts = 50.0 if survived else 25.0 * min(ep.get("survival_steps", 0) / 24000.0, 1.0)
    col = ep.get("collected", {})
    ev = ep.get("events", {})
    ms = ep.get("milestones", {})
    if col.get("log", 0) >= 3:
        pts += 5.0
    if col.get("wooden_sword", 0) >= 1 and col.get("wooden_pickaxe", 0) >= 1:
        pts += 12.0
    if "shelter" in ms:
        pts += 8.0
    if col.get("meat", 0) >= 1:
        pts += 8.0
    if ev.get("ate", 0) >= 1:
        pts += 7.0
    if col.get("cobblestone", 0) >= 1:
        pts += 4.0
    if col.get("coal", 0) >= 1 or col.get("torch", 0) >= 1 or ev.get("torch_placed", 0) >= 1:
        pts += 6.0
    return float(pts)


def dapg_update(model, optimizer, rollout_data, demo_ds, demo_rng, cfg, bc_coef, device, value_only=False):
    n = len(rollout_data["actions"])
    idx = np.arange(n)
    stats = defaultdict(list)

    for _ in range(cfg["epochs"]):
        np.random.shuffle(idx)
        stop = False
        for start in range(0, n, cfg["minibatch"]):
            mb = idx[start:start + cfg["minibatch"]]
            obs = to_tensors({k: rollout_data[k][mb] for k in ("vec", "pov", "mask")}, device)
            actions = torch.as_tensor(rollout_data["actions"][mb], device=device, dtype=torch.long)
            old_logp = torch.as_tensor(rollout_data["logp"][mb], device=device, dtype=torch.float32)
            adv = torch.as_tensor(rollout_data["adv"][mb], device=device, dtype=torch.float32)
            ret = torch.as_tensor(rollout_data["ret"][mb], device=device, dtype=torch.float32)
            online_labels = torch.as_tensor(rollout_data["labels"][mb], device=device, dtype=torch.long)

            # Teacher may suggest an action suppressed by the deployment guard.
            legal_label = obs["mask"].gather(1, online_labels.clamp_min(0)[:,None]).squeeze(1)
            online_labels = online_labels.masked_fill(~legal_label, -1)
            optimizer.zero_grad(set_to_none=True)
            if value_only:
                val = model.value_only(obs)
                vf = F.mse_loss(val, ret)
                stats["vf_loss"].append(float(vf.detach()))
                if not vf.requires_grad:
                    continue
                (cfg["vf_coef"] * vf).backward()
            else:
                logits, val = model(obs)
                loss, part = ppo_loss(
                    logits, val, obs["mask"], actions, old_logp, adv, ret, online_labels,
                    cfg["clip"], cfg["vf_coef"], cfg["ent_coef"], 0.25 * bc_coef,
                )
                if demo_ds is not None and bc_coef > 0.0:
                    d_ids = demo_rng.choice(len(demo_ds), size=max(len(mb), 32), replace=True, p=demo_ds.probability)
                    replay_loss, replay_parts = compute_bc_aux_loss(model, demo_ds.batch(d_ids), device)
                    loss = loss + bc_coef * replay_loss
                    part["replay_bc_loss"] = replay_parts["act_loss"]
                    part["replay_aux_loss"] = replay_parts["aux_loss"]

                for k, v in part.items():
                    stats[k].append(float(v))
                if cfg.get("target_kl") and part["approx_kl"] > 1.5 * cfg["target_kl"]:
                    stats["early_stop"].append(1.0)
                    stop = True
                    break
                if not loss.requires_grad:
                    continue
                loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["max_grad_norm"])
            stats["grad_norm"].append(float(grad_norm))
            optimizer.step()
        if stop:
            break

    return {k: round(float(np.mean(v)), 4) for k, v in stats.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--demos", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--sim-python", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-decisions", type=int, default=18432)
    parser.add_argument("--max-episodes", type=int, default=48)
    parser.add_argument("--rollout-steps", type=int, default=96)
    parser.add_argument("--minibatch", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--bc-coef", type=float, default=0.65)
    parser.add_argument("--bc-min", type=float, default=0.35)
    parser.add_argument("--bc-decay", type=float, default=0.988)
    parser.add_argument("--env", choices=("minerl", "mock"), default="minerl")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--routed", action="store_true")
    parser.add_argument("--seed-offset", type=int, default=25)
    parser.add_argument("--transition-focus", action="store_true")
    parser.add_argument("--live-handoff", action="store_true", help="Run frozen opener head until tool prerequisites before training specialist heads")
    parser.add_argument("--opener", type=Path, default=None, help="Frozen opener checkpoint for --live-handoff (defaults to --init)")
    parser.add_argument("--task-probs", type=str, default=None, help="Comma-separated task:weight pairs overriding default task_probs")
    parser.add_argument("--reroute-demos", action="store_true")
    parser.add_argument("--freeze-head0", action="store_true")
    args = parser.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261201)
    np.random.seed(20261201)
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rl_seeds = [int(s) for s in manifest["rl_seeds"]]
    if set(rl_seeds) & set(EVAL_SEEDS):
        raise ValueError("RL training seeds must be disjoint from official EVAL_SEEDS!")

    demo_ds = SkillDemos(args.demos, holdout=False, reroute_survive_day=args.reroute_demos)
    print("Replay rows:", len(demo_ds), flush=True)
    if args.routed:
        # Reserve replay mass for short transitions rarely observed in long trajectories.
        transition_macros = ("craft_pickaxe", "craft_sword", "craft_torch", "place_torch", "eat")
        groups = [np.flatnonzero(demo_ds.labels == MACRO_INDEX[name]) for name in transition_macros]
        fraction = 0.20 if args.transition_focus else 0.10
        if args.transition_focus:
            # Context column 22 holds a confirmed previous torch placement. Compare within each shard.
            from mc_rl.skill_model import BASE_VEC_DIM
            confirmed = []
            for start, end in zip(demo_ds.starts, demo_ds.starts[1:]):
                placed = demo_ds.vec[start:end, BASE_VEC_DIM + 22]
                action = demo_ds.labels[start:end-1]
                confirmed.extend(start + np.flatnonzero((placed[1:] > placed[:-1]) & (action == MACRO_INDEX["place_torch"])))
            if confirmed:
                groups[transition_macros.index("place_torch")] = np.asarray(confirmed)
            print("[replay] first confirmed torch placements", len(confirmed), flush=True)
        present = [ids for ids in groups if len(ids)]
        if present:
            demo_ds.probability *= 1.0 - fraction
            for ids in present:
                demo_ds.probability[ids] += fraction / (len(present) * len(ids))
        print("[replay] focus counts", dict(zip(transition_macros, map(len, groups))), flush=True)
    # Long rejected placement/craft sequences should not dominate rare transitions.
    for start, end in zip(demo_ds.starts, demo_ds.starts[1:]):
        seq = demo_ds.labels[start:end]
        repeated = np.flatnonzero((seq[1:]==seq[:-1]) & np.isin(seq[1:],
                   [MACRO_INDEX[k] for k in ("craft_sword","craft_pickaxe","place_torch","place_table","seal_above")]))
        demo_ds.probability[start+1+repeated] *= .05
    demo_ds.probability /= demo_ds.probability.sum()
    demo_rng = np.random.default_rng(20261202)
    model, _ = load_skill_checkpoint(args.init, device=args.device)
    # Keep Dropout deterministic during RL rollout/PPO so approx_kl measures true policy drift.
    for _mod in model.modules():
        if isinstance(_mod, torch.nn.Dropout):
            _mod.eval()
    opener_model = None
    if args.live_handoff:
        opener_path = args.opener or args.init
        opener_model, _ = load_skill_checkpoint(opener_path, device=args.device)
        opener_model.eval()
        for p in opener_model.parameters():
            p.requires_grad_(False)

    cfg = {
        "num_envs": args.workers,
        "rollout_steps": args.rollout_steps,
        "minibatch": args.minibatch,
        "epochs": args.epochs,
        "gamma": 0.992,
        "lam": 0.95,
        "clip": 0.2,
        "lr": args.lr,
        "ent_coef": 0.004,
        "vf_coef": 0.5,
        "max_grad_norm": 0.8,
        "target_kl": 0.018,
        "critic_warmup": 2,
        "bc_coef": args.bc_coef,
        "bc_min": args.bc_min,
        "bc_decay": args.bc_decay,
        "max_decisions": args.max_decisions,
        "max_episodes": args.max_episodes,
        "total_ticks": 1_800_000,
        "pov_size": POV_SIZE,
        "action_repeat": 8,
        "task_probs": {"survive_day": 0.55, "hunt": 0.15, "eat": 0.10, "torch": 0.20},
    }
    cfg["routed"] = args.routed
    cfg["live_handoff"] = args.live_handoff
    if args.opener is not None:
        cfg["opener"] = str(args.opener)
    if args.routed:
        cfg["rare_transition_replay_fraction"] = fraction
        cfg["task_probs"] = {"survive_day": 0.65, "nightfall": 0.12, "torch": 0.18, "hunt": 0.05}
    if args.transition_focus:
        cfg["task_probs"] = {"survive_day": 0.55, "torch": 0.25, "hunt": 0.12, "eat": 0.08}
        cfg["transition_focus"] = True
    if args.task_probs:
        cfg["task_probs"] = _parse_task_probs(args.task_probs)
    (args.run / "protocol.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Online teacher labels ON (privileged=True, expert=True) so DAPG gets both online expert + replay anchor!
    spec = {
        "kind": args.env,
        "privileged": True,
        "routed": args.routed,
        "expert": True,
        "pov_size": POV_SIZE,
        "action_repeat": 8,
        "skill_shaping": True,
        "launch_stagger": 2.5 if args.env == "minerl" else 0.0,
        "own_display": (args.env == "minerl"),
    }

    if args.freeze_head0 and getattr(model, "heads", None) is not None:
        for p in model.heads[0].parameters():
            p.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=1e-5)
    ret_std = RunningStd()
    running_ret = np.zeros(args.workers, dtype=np.float64)
    prev_ticks = np.zeros(args.workers, dtype=np.int64)

    task_names = list(cfg["task_probs"].keys())
    task_p = np.array([cfg["task_probs"][k] for k in task_names], dtype=np.float64)
    task_p /= task_p.sum()
    sched_rng = np.random.default_rng(20261203)
    seed_pool = list(sched_rng.permutation(rl_seeds))
    if args.routed:
        offset = args.seed_offset % len(seed_pool)
        seed_pool = seed_pool[offset:] + seed_pool[:offset]

    save_skill_checkpoint(args.run / "best.pt", model, extra={"stage": "init_from_bc"})
    best_composite = -1.0
    recent_day = deque(maxlen=12)
    recent_tasks = defaultdict(lambda: deque(maxlen=20))

    vec = CrossSubprocVecEnv(args.workers, spec, sim_python=args.sim_python, cwd=str(Path.cwd()))
    metrics_f = (args.run / "metrics.jsonl").open("a", encoding="utf-8")
    episodes_f = (args.run / "episodes.jsonl").open("a", encoding="utf-8")

    dispatched = total_decisions = total_ticks = episodes_started = episodes_done = crashes = update = 0
    opener_steps = handoff_count = 0
    obs = [None] * args.workers
    labels = [-1] * args.workers
    worker_task = [None] * args.workers
    handoff_ready = [False] * args.workers
    opener_water_streak = [0] * args.workers
    bc_coef = cfg["bc_coef"]
    t0 = time.monotonic()

    try:
        while dispatched < cfg["max_decisions"] and total_ticks < cfg["total_ticks"]:
            buf = [defaultdict(list) for _ in range(args.workers)]
            pending = {}
            resetting = set()
            counts = np.zeros(args.workers, dtype=np.int64)

            def start_idle():
                nonlocal episodes_started
                slots = min(
                    cfg["max_episodes"] - episodes_started,
                    cfg["max_decisions"] - dispatched - len(resetting),
                )
                if slots <= 0 or total_ticks >= cfg["total_ticks"]:
                    return
                idle = [i for i in range(args.workers) if obs[i] is None and i not in resetting and counts[i] < cfg["rollout_steps"]]
                for i in idle[:slots]:
                    # First worker prioritizes survive_day when present so we get steady survive_day checkpoints
                    task = "survive_day" if (i == 0 and episodes_started % 2 == 0 and "survive_day" in cfg["task_probs"]) else str(sched_rng.choice(task_names, p=task_p))
                    seed = int(seed_pool[episodes_started % len(seed_pool)])
                    rec = (i == 0 and task == "survive_day" and episodes_started % 6 == 0)
                    with (args.run / "starts.jsonl").open("a") as f:
                        print(json.dumps({"seed": seed, "task": task, "worker": i}), file=f)
                    episodes_started += 1
                    worker_task[i] = task
                    handoff_ready[i] = False
                    opener_water_streak[i] = 0
                    resetting.add(i)
                    vec.reset_one(i, task, seed, record=rec)

            def dispatch_steps():
                nonlocal dispatched
                slots = cfg["max_decisions"] - dispatched
                if slots <= 0 or total_ticks >= cfg["total_ticks"]:
                    return
                ready = [i for i in range(args.workers) if obs[i] is not None and i not in pending and counts[i] < cfg["rollout_steps"]][:slots]
                if not ready:
                    return
                opener_idx = [i for i in ready if not handoff_ready[i]]
                train_idx = [i for i in ready if handoff_ready[i]]
                if opener_idx:
                    ob = as_batch([obs[i] for i in opener_idx])
                    ob["vec"] = _override_task_in_vec(ob["vec"], opener_model, "survive_day")
                    with torch.no_grad():
                        o_act, _, _ = opener_model.act(to_tensors(ob, args.device))
                    o_act_np = o_act.cpu().numpy()
                    for j, i in enumerate(opener_idx):
                        act_id = int(o_act_np[j])
                        air_val = float(obs[i]["vec"][3] * 300.0)
                        if air_val < 275.0:
                            opener_water_streak[i] += 1
                            if opener_water_streak[i] % 12 == 0 and obs[i]["mask"][MACRO_INDEX["turn_left_big"]]:
                                act_id = MACRO_INDEX["turn_left_big"]
                            elif opener_water_streak[i] % 4 == 0 and obs[i]["mask"][MACRO_INDEX["turn_right_big"]]:
                                act_id = MACRO_INDEX["turn_right_big"]
                            elif obs[i]["mask"][MACRO_INDEX["forward_jump"]]:
                                act_id = MACRO_INDEX["forward_jump"]
                        elif air_val >= 295.0:
                            opener_water_streak[i] = 0
                        dispatched += 1
                        pending[i] = (False, None, None, None, act_id, 0.0, 0.0, -1)
                        vec.step_one(i, act_id)
                if train_idx:
                    batch = as_batch([obs[i] for i in train_idx])
                    with torch.no_grad():
                        act, logp, val = model.act(to_tensors(batch, args.device))
                    act_np, logp_np, val_np = act.cpu().numpy(), logp.cpu().numpy(), val.cpu().numpy()
                    for j, i in enumerate(train_idx):
                        dispatched += 1
                        pending[i] = (
                            True, batch["vec"][j], batch["pov"][j], batch["mask"][j],
                            int(act_np[j]), float(logp_np[j]), float(val_np[j]), int(labels[i]),
                        )
                        vec.step_one(i, int(act_np[j]))

            start_idle()
            dispatch_steps()
            while pending or resetting:
                for i, resp in vec.poll(set(pending) | resetting):
                    if i in resetting:
                        resetting.remove(i)
                        obs[i], labels[i] = resp
                        if obs[i] is None:
                            crashes += 1
                        else:
                            handoff_ready[i] = _is_handoff_ready(worker_task[i], obs[i], args.live_handoff)
                        continue
                    new_obs, rew, done, info, new_lbl = resp
                    is_train, vec_i, pov_i, mask_i, a_i, lp_i, v_i, lbl_i = pending.pop(i)
                    total_decisions += 1
                    if not is_train:
                        opener_steps += 1
                    if info.get("crash"):
                        crashes += 1
                        prev_ticks[i] = 0
                        running_ret[i] = 0.0
                        handoff_ready[i] = False
                        obs[i], labels[i] = None, -1
                        if buf[i]["dones"]:
                            buf[i]["dones"][-1] = 1.0
                        continue
                    if "ticks" in info:
                        dt = max(0, int(info["ticks"]) - int(prev_ticks[i]))
                        total_ticks += dt
                        prev_ticks[i] = int(info["ticks"])

                    if is_train:
                        running_ret[i] = running_ret[i] * cfg["gamma"] + float(rew)
                        ret_std.update(running_ret[i:i + 1])
                        scaled_r = float(rew) / ret_std.std
                        if done and info.get("truncated") and "final_obs" in info:
                            with torch.no_grad():
                                _, vf = model(to_tensors(as_batch([info["final_obs"]]), args.device))
                            scaled_r += cfg["gamma"] * float(vf.item())

                        b = buf[i]
                        for k, val in (
                            ("vec", vec_i), ("pov", pov_i), ("mask", mask_i),
                            ("actions", a_i), ("logp", lp_i), ("values", v_i),
                            ("rewards", scaled_r), ("dones", float(done)), ("labels", lbl_i),
                        ):
                            b[k].append(val)
                        counts[i] += 1

                    if done:
                        prev_ticks[i] = 0
                        running_ret[i] = 0.0
                        handoff_ready[i] = False
                        ep = info.get("episode")
                        if not info.get("crash") and ep is not None:
                            episodes_done += 1
                            recent_tasks[ep["task"]].append(ep)
                            if ep["task"] == "survive_day":
                                recent_day.append(ep)
                            episodes_f.write(json.dumps({"update": update, **ep}, ensure_ascii=False) + "\n")
                            episodes_f.flush()
                            if "replay" in info:
                                save_replay(str(args.run), f"e{episodes_done:03d}_{ep['task']}_{int(ep['score'])}", info["replay"])
                    else:
                        was_ready = handoff_ready[i]
                        handoff_ready[i] = was_ready or _is_handoff_ready(worker_task[i], new_obs, args.live_handoff)
                        if not was_ready and handoff_ready[i]:
                            handoff_count += 1
                            running_ret[i] = 0.0

                    obs[i], labels[i] = new_obs, new_lbl
                start_idle()
                dispatch_steps()

            if not counts.any():
                break

            last_vals = np.zeros(args.workers, dtype=np.float32)
            active = [i for i in range(args.workers) if obs[i] is not None and counts[i] > 0 and handoff_ready[i]]
            if active:
                with torch.no_grad():
                    _, v_t = model(to_tensors(as_batch([obs[i] for i in active]), args.device))
                last_vals[active] = v_t.cpu().numpy()

            parts = defaultdict(list)
            for i in range(args.workers):
                if not counts[i]:
                    continue
                b = buf[i]
                adv, ret = compute_gae(b["rewards"], b["values"], b["dones"], float(last_vals[i]), cfg["gamma"], cfg["lam"])
                parts["adv"].append(adv)
                parts["ret"].append(ret)
                for k in ("vec", "pov", "mask", "actions", "logp", "labels"):
                    parts[k].append(np.asarray(b[k]))

            data = {
                "vec": np.concatenate(parts["vec"]).astype(np.float32),
                "pov": np.concatenate(parts["pov"]),
                "mask": np.concatenate(parts["mask"]).astype(bool),
                "actions": np.concatenate(parts["actions"]).astype(np.int64),
                "logp": np.concatenate(parts["logp"]).astype(np.float32),
                "adv": np.concatenate(parts["adv"]).astype(np.float32),
                "ret": np.concatenate(parts["ret"]).astype(np.float32),
                "labels": np.concatenate(parts["labels"]).astype(np.int64),
            }

            warm = update < cfg["critic_warmup"]
            acting_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            up_stats = dapg_update(model, optimizer, data, demo_ds, demo_rng, cfg, bc_coef, args.device, value_only=warm)
            update += 1
            if not warm:
                bc_coef = max(cfg["bc_min"], bc_coef * cfg["bc_decay"])

            elapsed = round(time.monotonic() - t0, 1)
            fps = round(total_ticks / max(elapsed, 1e-3), 1)
            if "survive_day" in cfg["task_probs"]:
                comp_score = float(np.mean([episode_skill_composite_score(e) for e in recent_day])) if len(recent_day) >= 2 else None
            else:
                all_recent = [e for eps in recent_tasks.values() for e in eps]
                comp_score = float(np.mean([e["score"] for e in all_recent])) if len(all_recent) >= 2 else None

            task_brief = {
                t: {
                    "n": len(eps),
                    "score": round(float(np.mean([e["score"] for e in eps])), 1),
                    "succ": round(float(np.mean([e["success"] for e in eps])), 2),
                }
                for t, eps in recent_tasks.items() if eps
            }
            row = {
                "update": update,
                "decisions": total_decisions,
                "ticks": total_ticks,
                "episodes": episodes_done,
                "episodes_started": episodes_started,
                "opener_steps": opener_steps,
                "handoffs": handoff_count,
                "crashes": crashes,
                "elapsed_s": elapsed,
                "fps_ticks": fps,
                "bc_coef": round(bc_coef, 4),
                "composite_score": round(comp_score, 2) if comp_score is not None else None,
                "tasks": task_brief,
                **up_stats,
            }
            print(
                f"[dapg {update:3d}] dec={total_decisions:5d} ticks={total_ticks:7d} ep={episodes_done}/{episodes_started} "
                f"op={opener_steps} ho={handoff_count} "
                f"bc_w={bc_coef:.3f} bc_acc={up_stats.get('bc_acc',0):.2f} kl={up_stats.get('approx_kl',0):.3f} "
                f"comp={comp_score if comp_score is not None else -1:.1f} fps={fps:.0f} | "
                + " ".join(f"{t}:{v['score']:.0f}/{v['succ']:.2f}({v['n']})" for t, v in task_brief.items()),
                flush=True,
            )
            metrics_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            metrics_f.flush()

            save_skill_checkpoint(args.run / "last.pt", model, extra=row)
            if comp_score is not None and comp_score >= best_composite:
                best_composite = comp_score
                save_skill_checkpoint(args.run / "best.pt", model, extra=row, state_dict=acting_sd)
    finally:
        counts_at_exit = dict(dispatched=dispatched, decisions=total_decisions, episodes_started=episodes_started,
                              episodes=episodes_done, opener_steps=opener_steps, handoffs=handoff_count,
                              update=update, crashes=crashes)
        (args.run / "budget.json").write_text(json.dumps(counts_at_exit, indent=2))
        metrics_f.close()
        episodes_f.close()
        vec.close()


if __name__ == "__main__":
    main()
