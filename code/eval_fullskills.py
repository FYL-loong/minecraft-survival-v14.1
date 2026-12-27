"""Parallel Standard-Observation Multi-Seed Evaluator with Full Skill Telemetry & Replays."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

from survive_day.constants import DAY_COMPLETION_STEPS, EVAL_SEEDS
from survive_day.eval import AgentEnvView
from survive_day.scoring import completed_day, median
from survive_day.survive_specs import make_env


def _eval_one_seed(args):
    ckpt_path, seed, action_repeat, temperature, record, out_dir, env_kind, stagger, ablation = args
    time.sleep(float(stagger))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import torch
    torch.set_num_threads(1)

    from mc_rl.display import close_display, ensure_display
    from mc_rl.features import EpisodeMemory, pov_array, snapshot
    from mc_rl.render import save_replay
    from mc_rl.skill_model import POV_SIZE, load_skill_checkpoint
    from mc_rl.task_env import RECORD_KEYS
    from mc_rl.tasks import classify_death, get_task, TaskTracker
    from mc_rl.field_agent import FullSkillAgent

    if env_kind == "minerl":
        ensure_display(force_new=True)
        env = make_env(int(seed), action_repeat=int(action_repeat), strip_reward=True, resolution=(POV_SIZE, POV_SIZE))
    else:
        from mc_rl.mock_env import MockSurviveEnv
        env = MockSurviveEnv(seed=int(seed), action_repeat=int(action_repeat), privileged=False)

    if ablation == "full" and Path(ckpt_path).resolve() == Path("weights/temporal.pt").resolve() and temperature == .35:
        from submission import agent
        agent.reset()
    else:
        model, _ = load_skill_checkpoint(ckpt_path, device="cpu")
        agent = FullSkillAgent(model, temperature=float(temperature), ablation=ablation)
    from horizon.observer import Witness
    witness = Witness()
    from passage.record import Motion
    motion = Motion()
    view = AgentEnvView(env)

    # Purely external post-hoc observer for skill telemetry & HTML replay
    obs_mem = EpisodeMemory()
    tracker = TaskTracker(get_task("survive_day"))
    skills = {k: TaskTracker(get_task(k)) for k in ('wood','craft','tools','hunt','eat','torch','shelter','nightfall')}
    history = []
    phase = -1
    progress = Path(out_dir)/("progress_%s.jsonl"%seed)
    progress.write_text("")
    first = {}
    wood_turns = wood_reversals = turn_sign = 0
    frames, trace = [], []
    t0 = time.monotonic()

    try:
        raw = env.reset()
        obs_mem.observe(snapshot(raw))
        st = snapshot(raw, obs_mem)
        tracker.start(st, obs_mem)
        for sk in skills.values(): sk.start(st,obs_mem)
        history.append(st)
        done = False
        info = {"survival_steps": 0, "survived_day": False, "life": 20.0, "food": 20.0, "alive": True}
        step_idx = 0
        goal_trace, macro_counts = [], {}

        while not done:
            act = agent(raw, view)
            if record: witness.observe(agent,raw,int(info["survival_steps"]))
            if record: motion.observe(agent,raw,info["survival_steps"],act)
            macro_name = agent.pending
            goal_name = getattr(agent, "last_controller", None) or agent.current_goal or "survive_day"
            if not goal_trace or goal_trace[-1]["goal"] != goal_name:
                goal_trace.append({"ticks": int(info["survival_steps"]), "goal": goal_name})
            raw, _r, done, info = env.step(act)
            step_idx += 1
            if not agent.queue or done:
                env_ticks = int(info.get("survival_steps", step_idx * int(action_repeat)))
                duration = env_ticks - obs_mem.ticks
                obs_mem.ticks = env_ticks
                obs_mem.sealed = agent.mem.sealed
                obs_mem.table_pos = agent.mem.table_pos
                obs_mem.furnace_pos = agent.mem.furnace_pos
                curr = snapshot(raw, obs_mem)
                # A final-tick placement may be visible before MacroAgent sees the next observation.
                if macro_name == "seal_above" and agent._last_place is not None:
                    item, before = agent._last_place
                    if item in ("dirt", "cobblestone") and curr[item] < before[item]:
                        obs_mem.sealed += 1
                obs_mem.observe(curr)
                curr = snapshot(raw, obs_mem)
                if curr["alive"] < 0.5 or not info.get("alive", True):
                    curr["alive"] = 0.0
                history.append(curr)
                rew, newly = tracker.update(curr, macro_name, duration, None, final=done)
                achievements = []
                for name, sk in skills.items():
                    _, hits = sk.update(curr,macro_name,duration,None,final=done)
                    achievements.extend(name+"."+k for k in hits)
                for key in ("log","wooden_pickaxe","wooden_sword","meat","cobblestone","coal","torch","sealed"):
                    if curr.get(key,0)>0: first.setdefault(key,env_ticks)
                for key in ("ate","torch_placed","table_placed"):
                    if tracker.events.get(key): first.setdefault(key,env_ticks)
                if "log3" not in first:
                    if tracker.collected["log"]>=3: first["log3"]=env_ticks
                    if macro_name.startswith('turn_'):
                        direction = 1 if 'right' in macro_name else -1
                        wood_turns+=1
                        wood_reversals+=int(turn_sign == -direction)
                        turn_sign=direction
                if env_ticks//1000>phase or done or achievements:
                    phase=env_ticks//1000
                    with progress.open("a") as f:
                        print(json.dumps([env_ticks,goal_name,macro_name,round(curr['y'],1),curr['life'],curr['food'],dict(tracker.collected),first, achievements]),file=f)
                macro_counts[macro_name] = macro_counts.get(macro_name, 0) + 1
                if record and (len(agent.macros) % 3 == 0 or newly or achievements or done or goal_name in ("survey_wall","wall","mine","escape","escape_lift","support","risk_avoid","escape_rest") or (len(history)>1 and history[-2]["life"]!=curr["life"]) or macro_name in ("attack","eat","place_torch","craft_torch","seal_above")):
                    frames.append(pov_array(raw, POV_SIZE).copy())
                    entry = {k: curr.get(k) for k in RECORD_KEYS}
                    entry.update(mineral_targets=agent.mineral_targets,aid_views=agent.aid_views,risk_turns=agent.risk_turns,air=curr["air"],ore_counters=[agent.ore_targets,agent.ore_exposures,agent.ore_followups],escape_counters=[agent.escape_events,agent.escape_lifts],macro_index=len(agent.macros), history_sample=bool(len(agent.macros)%3==0 or newly or done), macro=macro_name, goal=goal_name, skills=achievements, cobblestone=curr["cobblestone"], reward=round(float(rew), 2), newly=list(newly), score=tracker.score)
                    trace.append(entry)
    finally:
        env.close()
        if env_kind == "minerl":
            close_display()

    alive_end = bool(info.get("alive", True)) and float(info.get("life") or 0.0) > 0.0
    ep_row = {
        "task": "survive_day",
        "seed": int(seed),
        "survival_steps": int(info["survival_steps"]),
        "survived_day": bool(info["survived_day"]),
        "alive": alive_end,
        "life": float(info["life"]) if info.get("life") is not None else 0.0,
        "food": float(info["food"]) if info.get("food") is not None else 0.0,
    }
    ep_row["completed_day"] = completed_day(ep_row)
    ep_row.update(success=ep_row["completed_day"], died=not alive_end)
    tsum = tracker.summary()
    col = tsum["collected"]
    ev = tsum["events"]
    ep_row.update(
        diagnostics={key:int(getattr(agent,key,0)) for key in ('ore_views', 'ore_targets', 'ore_exposures', 'ore_rechecks', 'ore_followups', 'ore_brakes', 'terrain_diversions', 'terrain_reroutes', 'terrain_landings', 'terrain_brakes', 'terrain_detours', 'escape_events', 'escape_moves', 'escape_returns', 'escape_lifts', 'escape_interrupts', 'roof_retries', 'roof_aborts', 'temporal_calls', 'changed_argmax', 'shift_milli', 'depth_updates', 'torch_delays', 'hazard_cactus', 'hazard_ravine', 'shore_exits', 'shore_relapses', 'wood_commits', 'risk_views', 'risk_alerts', 'risk_brakes', 'risk_turns', 'aid_views', 'aid_redirects', 'aid_resumes', 'aid_waits', 'mineral_calls', 'mineral_targets', 'mineral_candidates', 'mineral_fallbacks', 'long_probes', 'lava_stops', 'center_moves', 'rock_holds', 'floor_stops', 'saved_attacks', 'pass_views', 'step_ups', 'search_legs', 'detours', 'crossings', 'returns', 'pickup_stops', 'aim_releases', 'exit_steps', 'wet_moves', 'dig_adjusts', 'shelter_stops', 'carry_strides', 'atlas_changed', 'atlas_sampled', 'atlas_retained', 'atlas_direct', 'atlas_experts')},
        first=first, controllers=dict(agent.controllers), policy_calls=agent.policy_calls,
        protection={key:int(getattr(agent,key,0)) for key in
                    ("quarry_hits","quarry_probes","void_checks","emergency_climbs",
                     "placement_attempts","banks_avoided","stale_tracks")},
        wolf_vetoes=getattr(agent.pursuit,"blocked_wolves",0),
        turn_count_before_log3=wood_turns, direction_changes_before_log3=wood_reversals,
        hunt_sightings=getattr(agent.pursuit,"sightings",0), strikes=getattr(agent.pursuit,"strikes",0),
        skill_milestones={k:sk.summary()["milestones"] for k,sk in skills.items()},
        score=tsum["score"],
        milestones=tsum["milestones"],
        achievements=tsum["achievements"],
        collected=col,
        events=ev,
        shaft_depth=round(float(tsum["shaft_depth"]), 2),
        both_tools=(col.get("wooden_sword", 0) >= 1 and col.get("wooden_pickaxe", 0) >= 1),
        hunted_meat=(col.get("meat", 0) >= 1),
        ate_meat=(ev.get("ate", 0) >= 1),
        mined_stone_or_coal=(col.get("cobblestone", 0) >= 1 or col.get("coal", 0) >= 1),
        mined_coal=(col.get("coal", 0) >= 1),
        crafted_or_lit_torch=(col.get("torch", 0) >= 1 or ev.get("torch_placed", 0) >= 1),
        sheltered_before_night=("shelter" in tsum["milestones"]),
        death_cause=classify_death(history) if not alive_end else None,
        rescue_macros=agent.rescue_macros, water_macros=agent.safety_actions,
        interrupted_macros=getattr(agent, "interrupted_macros", 0),
        decisions=len(agent.macros), goal_trace=goal_trace, macro_counts=macro_counts,
        elapsed_s=round(time.monotonic() - t0, 1),
    )

    ep_row["field14"] = dict(getattr(agent,"field_stats",{}))
    if record and frames and out_dir:
        import numpy as np
        motion.write(out_dir,seed,raw,ep_row["survival_steps"])
        witness.write(out_dir,seed,raw,ep_row["survival_steps"])
        save_replay(
            str(out_dir),
            f"seed_{seed}",
            {"frames": np.stack(frames), "trace": trace, "episode": ep_row, "seed": int(seed)},
        )

    (Path(out_dir)/("episode_%s.json"%seed)).write_text(json.dumps(ep_row,indent=2))
    return ep_row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="*", default=list(EVAL_SEEDS))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--action-repeat", type=int)
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--env", choices=("minerl", "mock"), default="minerl")
    parser.add_argument("--ablation", choices=("full","uniform","uniform_actor","no_hunt","no_focus"),default="full")
    args=parser.parse_args()
    if args.action_repeat not in (None,1): parser.error("repeat=1 required")
    args.action_repeat=1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_dir = args.out.parent / args.out.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            str(args.checkpoint.resolve()), int(s), int(args.action_repeat),
            float(args.temperature), bool(args.record), str(out_dir), args.env, (idx % args.workers) * 2.5, args.ablation,
        )
        for idx, s in enumerate(args.seeds)
    ]

    episodes = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_eval_one_seed, t): t[1] for t in tasks}
        for fut in as_completed(futs):
            row = fut.result()
            episodes.append(row)
            print(
                f"[eval] seed={row['seed']:4d} steps={row['survival_steps']:5d} day={int(row['completed_day'])} "
                f"tools={int(row['both_tools'])} hunt={int(row['hunted_meat'])} ate={int(row['ate_meat'])} "
                f"mine={int(row['mined_stone_or_coal'])} coal={int(row['mined_coal'])} torch={int(row['crafted_or_lit_torch'])} "
                f"shelter={int(row['sheltered_before_night'])} death={row['death_cause']}",
                flush=True,
            )

    episodes.sort(key=lambda r: args.seeds.index(r["seed"]))
    n = len(episodes)
    report = {
        "env": args.env,
        "checkpoint": str(args.checkpoint),
        "policy": args.ablation,
        "policy_seed": 844,
        "telemetry": "macro_end",
        "pov_size": [128, 128],
        "action_repeat": args.action_repeat,
        "temperature": args.temperature,
        "completion_threshold": DAY_COMPLETION_STEPS,
        "completed_day_count": sum(1 for e in episodes if e["completed_day"]),
        "survived_day_count": sum(1 for e in episodes if e["survived_day"]),
        "median_survival_steps": median(e["survival_steps"] for e in episodes),
        "skill_counts": {
            "log3": sum(1 for e in episodes if e["collected"].get("log", 0) >= 3),
            "both_tools": sum(1 for e in episodes if e["both_tools"]),
            "sheltered_before_night": sum(1 for e in episodes if e["sheltered_before_night"]),
            "hunted_meat": sum(1 for e in episodes if e["hunted_meat"]),
            "ate_meat": sum(1 for e in episodes if e["ate_meat"]),
            "mined_stone_or_coal": sum(1 for e in episodes if e["mined_stone_or_coal"]),
            "mined_coal": sum(1 for e in episodes if e["mined_coal"]),
            "crafted_or_lit_torch": sum(1 for e in episodes if e["crafted_or_lit_torch"]),
            "torch_crafted": sum(e["collected"].get("torch",0)>0 for e in episodes),
            "torch_placed": sum(e["events"].get("torch_placed",0)>0 for e in episodes),
            "seals_before_10000": sum(e["first"].get("sealed",24000)<10000 for e in episodes),
            "total_episodes": n,
        },
        "episodes": episodes,
    }
    if args.record:
        from mc_rl.render import render_all_replays
        render_all_replays(str(out_dir))
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
