"""Full-Skill Teacher (Wood + Tools + Hunt/Eat + Surface/Shaft Mine/Torch + Shelter),
privileged visual grounding label extraction, and multi-skill shaped training wrapper.
"""

import math
import numpy as np

from mc_rl.expedition import goal as public_goal, restrict, DUSK
from mc_rl.expert import Expert, REACH, target_angles
from mc_rl.features import MEAT_ITEMS
from mc_rl.macros import expand_field, MACROS, MACRO_INDEX, action_mask
from mc_rl.privileged import ANIMALS, CODE_NAMES, GRID_MIN, GRID_SHAPE, MEAT_DROPS, grid_index
from mc_rl.skill_model import POV_SIZE, SkillMemory, build_skill_vec
from mc_rl.subgoals import DuskGuard, survival_subgoal
from mc_rl.tasks import TASK_INDEX, get_task
from mc_rl.task_env import TaskEnv


def extract_visual_aux(state, priv):
    """Compute training-only visual grounding targets from privileged obs:
    - ray_label (int64 in 0..5):
        0: none / far / other
        1: log_far (> 4.0)
        2: log_reach (<= 4.0)
        3: animal_reach (<= 3.8)
        4: stone_or_coal_reach (<= 4.0)
        5: leaves_or_dirt_reach (<= 2.5)
    - compass_target (float32[6]):
        [has_log, has_animal, has_coal, sin_log, sin_animal, sin_coal]
    """
    ray_label = 0
    if priv is not None:
        ray = priv.get("ray")
        if ray:
            hit = ray.get("hit")
            kind = ray.get("type")
            dist = float(ray.get("distance", 99.0))
            if hit == "block" and kind == "log":
                ray_label = 2 if dist <= REACH else 1
            elif hit == "entity" and kind in ANIMALS and dist <= 3.8:
                ray_label = 3
            elif hit == "block" and kind in ("stone", "coal_ore") and dist <= REACH:
                ray_label = 4
            elif hit == "block" and kind in ("leaves", "dirt", "sand") and dist <= 2.5:
                ray_label = 5

    compass = np.zeros(6, dtype=np.float32)
    if priv is None:
        return ray_label, compass

    def _nearest_sin(points):
        if not points:
            return 0.0, 0.0
        best = min(points, key=lambda p: p[0] * p[0] + p[2] * p[2] + 0.35 * p[1] * p[1])
        yaw_t = math.degrees(math.atan2(-best[0], best[2]))
        rel = math.radians((yaw_t - state["yaw"] + 180.0) % 360.0 - 180.0)
        # Only mark "visible/relevant in front hemisphere or close"
        in_front = 1.0 if (math.cos(rel) > 0.15 or math.hypot(best[0], best[2]) <= 4.0) else 0.5
        return in_front, float(math.sin(rel))

    logs = [p for p in (priv.get("logs") or []) if -1.0 <= p[1] <= 4.0]
    entities = priv.get("entities") or []
    animals = [(e["dx"], e["dy"], e["dz"]) for e in entities if e["name"] in ANIMALS or e["name"] in MEAT_DROPS]

    coals = []
    grid = priv.get("grid")
    if grid is not None and len(grid) == GRID_SHAPE[0] * GRID_SHAPE[1] * GRID_SHAPE[2]:
        off = priv.get("grid_offset", (0.0, 0.0, 0.0))
        for flat in np.nonzero(np.asarray(grid) == 6)[0]:
            flat = int(flat)
            x = flat % GRID_SHAPE[0]
            z = (flat // GRID_SHAPE[0]) % GRID_SHAPE[2]
            y = flat // (GRID_SHAPE[0] * GRID_SHAPE[2])
            coals.append((x + GRID_MIN[0] + 0.5 + off[0], y + GRID_MIN[1] + 0.5 + off[1], z + GRID_MIN[2] + 0.5 + off[2]))

    hl, sl = _nearest_sin(logs)
    ha, sa = _nearest_sin(animals)
    hc, sc = _nearest_sin(coals)
    compass[:] = (hl, ha, hc, sl, sa, sc)
    return int(ray_label), compass


class FullSkillExpert(Expert):
    """Expert demonstrating the complete skill chain:
    Wood (3 logs) -> Table + Extra Sticks + Sword + Pickaxe ->
    Daytime Hunt/Eat (Cow/Pig/Sheep/Chicken/Rabbit) + Surface Coal/Stone Mining ->
    Pre-Sunset Pickaxe Shelter -> Underground Stone/Coal Quarry + Torch Lighting -> Survive Day.
    """

    def __init__(self, seed=0, eat_below=19, shelter_tick=10200, hunt_until=9800):
        super().__init__(seed=seed, eat_below=eat_below, shelter_tick=shelter_tick, hunt_until=hunt_until)

    def craft_chain_with_spare_sticks(self, state, want_tools=True, tracker=None):
        """Budget 3 sticks for tools and one for lighting."""
        placed = tracker is not None and tracker.events.get("table_placed", 0) > 0
        both_tools = state["wooden_sword"] >= 1 and state["wooden_pickaxe"] >= 1
        target_sticks = 1 if not want_tools else 1 + int(not state["wooden_sword"]) + 2 * int(not state["wooden_pickaxe"])
        need_planks = 4 + (5 if (want_tools and not both_tools) else 0) + (4 if state["stick"] < target_sticks else 0)
        if state["log"] >= 1 and state["planks"] < need_planks:
            return "craft_planks"
        if state["crafting_table"] < 1 and not placed and state["planks"] >= 4:
            if state["stick"] < 2 and state["planks"] >= 6:
                return "craft_stick"
            return "craft_table"
        if state["stick"] < target_sticks and state["planks"] >= 2:
            return "craft_stick"
        if state["crafting_table"] >= 1 and not placed:
            self.place_tries += 1
            if self.place_tries % 3 == 0:
                return "turn_right_big" if self.place_tries % 6 == 0 else "back"
            return "place_table"
        if want_tools and state["table_near"] > 0.5:
            if state["wooden_sword"] < 1 and state["planks"] >= 2 and state["stick"] >= 1:
                return "craft_sword"
            if state["wooden_pickaxe"] < 1 and state["planks"] >= 3 and state["stick"] >= 2:
                return "craft_pickaxe"
        return None

    def _safe_below_for_quarry(self, priv):
        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_SHAPE[0] * GRID_SHAPE[1] * GRID_SHAPE[2]:
            return False
        c1 = int(grid[grid_index(0, -1, 0)])
        c2 = int(grid[grid_index(0, -2, 0)])
        # Solid dirt(4), stone(5), or coal_ore(6); avoid air(1)/water(7)/lava(8) caves
        return c1 in (4, 5, 6) and c2 not in (1, 7, 8)

    def _mine_shaft_wall_coal(self, state, priv):
        coals = [
            p for p in self._blocks(priv, ("coal_ore",))
            if -0.8 <= p[1] <= 2.4 and math.hypot(p[0], p[2]) <= 2.3 and self._key(state, p) not in self.blacklist
        ]
        if not coals:
            return None
        if state["wooden_pickaxe"] >= 1 and state["hand"] != "wooden_pickaxe":
            return "equip_pickaxe"
        best = min(coals, key=lambda p: math.hypot(p[0], p[2]) + 0.4 * abs(p[1] - 1.0))
        yaw, pitch, _horiz = target_angles(*best)
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        look = self._pitch_towards(state, pitch, tolerance=12.0)
        if look:
            return look
        self.chops += 1
        if self.chops > 10:
            self.blacklist.add(self._key(state, best))
            self.chops = 0
        return "chop"

    def shelter_and_quarry(self, state, tracker, priv=None):
        """Dig 3-block shelter, seal overhead, then safely mine stone/coal & place torch inside!"""
        depth = self.shaft_depth(state)
        seal_blocks = state["dirt"] + state["cobblestone"]

        # While not yet sealed, equip pickaxe so stone at depth 1-2 never blocks digging
        is_sealed = state["sky"] < 0.5 and depth is not None and depth >= 2.0 and state["sealed"] >= 1
        if not is_sealed:
            if state["wooden_pickaxe"] >= 1 and state["hand"] != "wooden_pickaxe":
                return "equip_pickaxe"
            if depth is None:
                ground = self._ground(priv)
                diggable = ground in (4, 5, 6) if state["wooden_pickaxe"] >= 1 else (ground == 4)
                if ground is not None and not diggable and seal_blocks < 2 and self.ground_search < 150:
                    self.ground_search += 1
                    return self.wander(state, priv)
                self.shaft_anchor = (state["x"], state["y"], state["z"])
                self.seal_tries = 0
                return "dig_down"
            if depth >= 2.0:
                self.committed = True
            stone_blocked = self._ground(priv) == 5 and state["wooden_pickaxe"] < 1
            if (depth < 3.0 and not (depth >= 2.0 and stone_blocked)) or seal_blocks < 1:
                return "dig_down"
            self.seal_tries += 1
            if self.seal_tries > 8:
                self.seal_tries = 0
                return "dig_down"
            return "seal_above"

        # ---- Inside Sealed Shelter: Execute Torch Lighting, Underground Mining & Eating ----
        if state["coal"] >= 1 and state["torch"] < 1:
            if state["stick"] < 1 and state["planks"] >= 2:
                return "craft_stick"
            if state["stick"] >= 1:
                return "craft_torch"

        if state["torch"] >= 1 and tracker.events.get("torch_sealed", 0) < 1:
            return "place_torch"

        # Mine adjacent coal in shaft wall or quarry 2-3 blocks deeper into stone layer
        if state["wooden_pickaxe"] >= 1 and state["air"] >= 295 and state["y"] > 50:
            if state["coal"] < 2:
                wall_act = self._mine_shaft_wall_coal(state, priv)
                if wall_act is not None:
                    return wall_act
            want_more_quarry = (tracker.collected["cobblestone"] < 4 or (state["coal"] < 1 and depth < 5.5))
            if want_more_quarry and depth < 5.5 and self._safe_below_for_quarry(priv):
                if state["hand"] != "wooden_pickaxe":
                    return "equip_pickaxe"
                return "dig_down"

        # Eat inside shelter if we have meat and any hunger deficit
        if state["meat"] >= 1 and state["food"] < 20 and (
            tracker.events.get("ate", 0) < 1 or state["food"] <= 18
        ):
            return self.eat(state)

        if state["wooden_sword"] >= 1 and state["hand"] != "wooden_sword":
            return "equip_sword"
        return "sneak"

    def sprint_jump(self, state, priv):
        if self.in_danger(state) or self._hazard_ahead(state, priv):
            return self.go_home(state, self.mem) if self.in_danger(state) else "turn_right_big"
        if state["stuck"] >= 2:
            ray = (priv or {}).get("ray")
            if ray and ray["hit"] == "block" and ray["type"] in ("leaves", "dirt", "sand") and ray["distance"] <= 2.0:
                return "chop"
            if state["stuck"] >= 8:
                self.turn_dir = -self.turn_dir
            return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
        if abs(state["pitch"]) > 20:
            return "look_level"
        return "sprint_jump"

    def _fast_hunt(self, state, priv, always_sprint=False):
        if state["wooden_sword"] >= 1 and state["hand"] != "wooden_sword":
            return "equip_sword"
        entities = (priv or {}).get("entities") or []
        has_prey = any(e["name"] in ANIMALS or e["name"] in MEAT_DROPS for e in entities)
        if has_prey:
            return self.hunt(state, priv)
        self.wander_steps += 1
        if self.wander_steps % 30 == 0:
            return "turn_right" if self.rng.random() < 0.5 else "turn_left"
        if always_sprint or self.wander_steps % 3 == 0:
            return self.sprint_jump(state, priv)
        return self.wander(state, priv)

    def act(self, state, priv, mem, tracker):
        name = self.task.name
        self.mem = mem
        if state["air"] < 290 and name != "shelter":
            return self.go_home(state, mem)

        if name == "torch":
            if tracker.collected["log"] < 3 and state["wooden_pickaxe"] < 1:
                return self.chop_toward(state, priv)
            step = self.craft_chain_with_spare_sticks(state, want_tools=True, tracker=tracker)
            if state["wooden_pickaxe"] < 1:
                if step:
                    return step
                if state["table_offset"] and state["table_near"] < 0.5 and state["planks"] >= 3 and state["stick"] >= 2:
                    yaw, _, _ = target_angles(*state["table_offset"])
                    return self._turn_towards(state, yaw) or self._go(state, priv)
                return self.chop_toward(state, priv)
            if state["stick"] < 1 and state["planks"] >= 2:
                return "craft_stick"
            if state["stick"] < 1 and state["planks"] < 2 and state["log"] >= 1:
                return "craft_planks"
            if state["coal"] >= 1 and state["stick"] >= 1 and state["torch"] < 1:
                return "craft_torch"
            if state["torch"] >= 1 and tracker.events.get("torch_placed", 0) < 1:
                self.place_tries += 1
                if self.place_tries % 3 == 0:
                    return "turn_right_big" if self.place_tries % 6 == 0 else "back"
                return "place_torch"
            if tracker.events.get("torch_placed", 0) >= 1:
                return "sneak"
            if state["hand"] != "wooden_pickaxe":
                return "equip_pickaxe"
            wall_act = self._mine_shaft_wall_coal(state, priv)
            if wall_act:
                return wall_act
            coals = [p for p in self._blocks(priv, ("coal_ore",)) if -0.5 <= p[1] <= 3.6 and self._key(state, p) not in self.blacklist]
            if coals:
                return self.chop_toward(state, priv, kinds=("coal_ore",))
            # Explore surface with sprint_jump first (like survive_day) to find exposed coal cliffs,
            # then dig a bounded safe shaft after tick 4500 if none found on the surface.
            if mem.ticks >= 4500 and self._safe_below_for_quarry(priv) and state["y"] > 36:
                depth = self.shaft_depth(state)
                if depth is None:
                    self.shaft_anchor = (state["x"], state["y"], state["z"])
                    return "dig_down"
                if depth < 12.0:
                    return "dig_down"
            if self.wander_steps % 3 == 0:
                self.wander_steps += 1
                return self.sprint_jump(state, priv)
            return self.wander(state, priv)

        if name == "hunt":
            if state["wooden_sword"] < 1:
                if tracker.collected["log"] < 3 and state["planks"] < 6:
                    return self.chop_toward(state, priv)
                return self.craft_chain(state, want_tools=True, tracker=tracker, sword_first=True) or self.chop_toward(state, priv)
            return self._fast_hunt(state, priv)

        if name == "eat":
            if state["meat"] >= 1 and state["food"] < 20:
                return self.eat(state)
            if state["meat"] >= 1:
                self.wander_steps += 1
                if self.wander_steps % 35 == 0:
                    return "turn_right_big" if self.rng.random() < 0.5 else "turn_left_big"
                return self.sprint_jump(state, priv)
            if state["wooden_sword"] < 1:
                placed = tracker is not None and tracker.events.get("table_placed", 0) > 0
                if state["log"] >= 1 and state["planks"] < (8 if (state["crafting_table"] < 1 and not placed) else 4):
                    return "craft_planks"
                if tracker.collected["log"] < 2 and state["planks"] < 8 and state["crafting_table"] < 1 and not placed:
                    return self.chop_toward(state, priv)
                if state["crafting_table"] < 1 and not placed and state["planks"] >= 4:
                    return "craft_table"
                if state["stick"] < 1 and state["planks"] >= 2:
                    return "craft_stick"
                if state["crafting_table"] >= 1 and not placed:
                    self.place_tries += 1
                    if self.place_tries % 3 == 0:
                        return "turn_right_big" if self.place_tries % 6 == 0 else "back"
                    return "place_table"
                if state["table_near"] > 0.5 and state["planks"] >= 2 and state["stick"] >= 1:
                    return "craft_sword"
                if state["table_offset"] and state["table_near"] < 0.5 and state["planks"] >= 2 and state["stick"] >= 1:
                    yaw, _, _ = target_angles(*state["table_offset"])
                    return self._turn_towards(state, yaw) or self._go(state, priv)
                return self.chop_toward(state, priv)
            return self._fast_hunt(state, priv, always_sprint=False)

        if name == "shelter":
            return self.shelter_and_quarry(state, tracker, priv)

        if name in ("nightfall", "survive_day"):
            hungry = state["food"] < self.eat_below and state["meat"] >= 1
            return self.survival_strategy(state, priv, mem, tracker, hungry)

        return super().act(state, priv, mem, tracker)

    def survival_strategy(self, state, priv, mem, tracker, hungry):
        both_tools = state["wooden_sword"] >= 1 and state["wooden_pickaxe"] >= 1
        ate_done = tracker.events.get("ate", 0) >= 1
        coal_done = tracker.collected["coal"] >= 1 or state["torch"] >= 1 or tracker.events.get("torch_placed", 0) >= 1

        # Enter shelter before sunset, on low HP, once committed, or early if all daytime skills done
        all_day_skills_done = both_tools and ate_done and coal_done and mem.ticks >= 7200
        if (
            self.shaft_anchor is not None
            or mem.ticks >= self.shelter_tick
            or state["life"] < 9
            or all_day_skills_done
        ):
            return self.shelter_and_quarry(state, tracker, priv)

        # Eat immediately if holding/owning meat and food < 20 (unlocks hold_meat + ate)
        if state["meat"] >= 1 and state["food"] < 20 and (not ate_done or state["food"] <= 16):
            return self.eat(state)

        # Phase 1: Collect 3 logs & craft sword + pickaxe + spare sticks
        if not both_tools:
            if tracker.collected["log"] < 3 and state["planks"] < 11:
                return self.chop_toward(state, priv)
            craft = self.craft_chain_with_spare_sticks(state, want_tools=True, tracker=tracker)
            if craft:
                return craft
            if state["table_offset"] and state["table_near"] < 0.5 and state["planks"] >= 2 and state["stick"] >= 1:
                yaw, _, _ = target_angles(*state["table_offset"])
                return self._turn_towards(state, yaw) or self._go(state, priv)
            return self.chop_toward(state, priv)

        # Ensure spare sticks exist while planks remain
        if state["stick"] < 1 and state["planks"] >= 2:
            return "craft_stick"
        if state["stick"] < 1 and state["planks"] < 2 and state["log"] >= 1:
            return "craft_planks"

        # Phase 2A: Opportunistic surface coal_ore & torch crafting/placing
        if state["coal"] >= 1 and state["stick"] >= 1 and state["torch"] < 1:
            return "craft_torch"
        if state["torch"] >= 2 and tracker.events.get("torch_placed", 0) < 1:
            return "place_torch"  # Keep remaining torches for sealed shelter!

        coals = [
            p for p in self._blocks(priv, ("coal_ore",))
            if -2.0 <= p[1] <= 3.6 and self._key(state, p) not in self.blacklist
        ]
        if coals and state["coal"] < 2 and mem.ticks < 9600:
            if state["hand"] != "wooden_pickaxe":
                return "equip_pickaxe"
            return self.chop_toward(state, priv, kinds=("coal_ore",))

        # Surface stone mining if exposed stone is very close (< 4 blocks) and we have 0 cobble
        if tracker.collected["cobblestone"] < 2 and mem.ticks < 9000:
            stones = [
                p for p in self._blocks(priv, ("stone",))
                if -1.2 <= p[1] <= 3.0 and math.hypot(p[0], p[2]) <= 4.0 and self._key(state, p) not in self.blacklist
            ]
            if stones:
                if state["hand"] != "wooden_pickaxe":
                    return "equip_pickaxe"
                return self.chop_toward(state, priv, kinds=("stone",))

        # Phase 2B: Active Hunting (Cow, Pig, Sheep, Chicken, Rabbit)
        if tracker.collected["meat"] < 2 and mem.ticks < self.hunt_until:
            entities = (priv or {}).get("entities") or []
            has_prey = any(e["name"] in ANIMALS or e["name"] in MEAT_DROPS for e in entities)
            if has_prey:
                return self.hunt(state, priv)
            # Fast exploration to encounter animals & coal cliffs
            if state["wooden_sword"] >= 1 and state["hand"] != "wooden_sword":
                return "equip_sword"
            if self.wander_steps % 3 == 0:
                self.wander_steps += 1
                return self.sprint_jump(state, priv)
            return self.wander(state, priv)

        return self.wander(state, priv)


class SkillTaskEnv(TaskEnv):
    """TaskEnv augmented with standard SkillMemory (100-dim vec) & optional multi-skill RL shaping."""

    expand_action = staticmethod(expand_field)

    def __init__(self, base_factory, action_repeat=8, record=False, record_every=1,
                 expert=None, pov_size=POV_SIZE, skill_shaping=False, routed=False):
        super().__init__(
            base_factory,
            action_repeat=action_repeat,
            record=record,
            record_every=record_every,
            expert=expert,
            pov_size=pov_size,
        )
        self.skill_mem = SkillMemory()
        self.routed = routed
        self.skill_shaping = bool(skill_shaping)
        self.obs_size = 100

    def reset(self, task=None, seed=0):
        self.skill_mem = SkillMemory()
        self.dusk_guard = DuskGuard()
        self.awarded_skills = set()
        self.extra_skill_reward = {}
        return super().reset(task=task, seed=seed)

    def current_goal(self):
        if self.routed and self.task.name == "survive_day":
            return public_goal(self.state, self.skill_mem)
        return self.task.name

    def observation_mask(self):
        mask = action_mask(self.state).copy()
        if self.routed:
            restrict(mask, self.state, self.skill_mem)
        return mask

    def conditioned_vec(self):
        task_index = self.task_index
        if self.routed and self.task.name == "survive_day":
            task_index = TASK_INDEX[public_goal(self.state, self.skill_mem)]
        return build_skill_vec(self.state, self.skill_mem, task_index)

    def observation(self, raw):
        self.state["table_place_fails"] = self.skill_mem.table_place_fails
        obs = super().observation(raw)
        obs["vec"] = self.conditioned_vec()
        obs["mask"] = self.observation_mask()
        return obs

    def expert_action(self):
        if self.expert is None:
            return -1
        if self.routed and self.task.name == "survive_day":
            subgoal = public_goal(self.state, self.skill_mem)
            if subgoal != self.task.name:
                orig_task = self.task
                orig_expert_task = getattr(self.expert, "task", orig_task)
                try:
                    target_task = get_task(subgoal)
                    self.task = target_task
                    self.expert.task = target_task
                    return super().expert_action()
                finally:
                    self.task = orig_task
                    self.expert.task = orig_expert_task
        return super().expert_action()

    def step(self, action_index):
        self.state["table_place_fails"] = self.skill_mem.table_place_fails
        prev_state = dict(self.state)
        prev_ticks = self.mem.ticks
        action_index = int(action_index)
        cur_mask = self.observation_mask()
        macro_intended = MACROS[action_index] if 0 <= action_index < len(MACROS) else "noop"
        if not cur_mask[action_index]:
            macro_intended = "noop"
            action_index = MACRO_INDEX["noop"]

        # Step underlying TaskEnv (note: TaskEnv calls self.observation(raw) at the end,
        # so we update skill_mem right inside or immediately refreshvec!)
        obs, reward, done, info = super().step(action_index)
        actual_macro = info.get("macro", macro_intended)
        self.skill_mem.update_from_transition(prev_state, self.state, actual_macro)
        self.state["table_place_fails"] = self.skill_mem.table_place_fails
        obs["vec"] = self.conditioned_vec()
        obs["mask"] = self.observation_mask()

        if self.skill_shaping and self.task.name == "survive_day":
            bonus = 0.0
            st = self.state
            tr = self.tracker
            # Reward early real pickups once, penalize repeated stationary swings without inventory progress.
            if actual_macro == "chop" and st['log']==prev_state['log'] and st['ticks'] < 8500:
                if self.skill_mem.recent_macros[-3:] == [MACRO_INDEX['chop']]*3:
                    bonus -= 0.35
                    self.extra_skill_reward["stalled"] = self.extra_skill_reward.get("stalled",0) - 0.35
            once_bonuses = (
                ("first_log", tr.collected["log"] >= 1, 3 + 3 * max(0,1-st["ticks"]/2400)),
                ("kit_logs", tr.collected["log"] >= 3, 5 + 4 * max(0,1-st["ticks"]/4200)),
                ("sword", st["wooden_sword"] >= 1, 8.0),
                ("pickaxe", st["wooden_pickaxe"] >= 1, 8.0),
                ("meat1", tr.collected["meat"] >= 1, 14.0),
                ("meat2", tr.collected["meat"] >= 2, 6.0),
                ("ate", tr.events.get("ate", 0) >= 1, 16.0),
                ("cobble1", tr.collected["cobblestone"] >= 1, 8.0),
                ("cobble4", tr.collected["cobblestone"] >= 4, 5.0),
                ("coal1", tr.collected["coal"] >= 1, 18.0),
                ("torch1", tr.collected["torch"] >= 1, 14.0),
                ("torch_placed", tr.events.get("torch_placed", 0) >= 1, 12.0),
                ("torch_sealed", tr.events.get("torch_sealed", 0) >= 1, 10.0),
            )
            for key, cond, val in once_bonuses:
                if cond and key not in self.awarded_skills:
                    self.awarded_skills.add(key)
                    bonus += val
                    self.extra_skill_reward["skill_" + key] = val

            if self.routed:
                anchor = self.skill_mem.dig_anchor
                in_shaft = anchor is not None and math.hypot(st["x"] - anchor[0], st["z"] - anchor[2]) <= 1.5 and st["y"] <= anchor[1] - 1
                covered = in_shaft and st["sky"] < 0.5 and st["sealed"] >= 1
                if covered and self.skill_mem.shaft_depth >= 3 and st["wooden_pickaxe"] and DUSK <= self.mem.ticks <= 12600 and "pick_shelter" not in self.awarded_skills:
                    self.awarded_skills.add("pick_shelter")
                    self.extra_skill_reward["pick_shelter"] = 12.0
                    bonus += 12.0
                if prev_ticks < 12600 <= self.mem.ticks and "shelter" not in tr.done:
                    self.extra_skill_reward["missed_sunset"] = -10.0
                    bonus -= 10.0
                both_tools_now = st["wooden_sword"] >= 1 and st["wooden_pickaxe"] >= 1
                if covered and self.mem.ticks < DUSK and st["life"] > 10 and "early_bury" not in self.awarded_skills:
                    self.awarded_skills.add("early_bury")
                    self.extra_skill_reward["early_bury"] = -12.0
                    bonus -= 12.0
                if not in_shaft and prev_state["y"] - st["y"] >= 4 and prev_state["life"] - st["life"] >= 3:
                    self.extra_skill_reward["fall_damage"] = self.extra_skill_reward.get("fall_damage", 0.0) - 4.0
                    bonus -= 4.0

            dt = max(0, self.mem.ticks - prev_ticks)
            if st["air"] < 285.0:
                pen = -0.04 * dt * ((285.0 - st["air"]) / 285.0)
                bonus += pen
                self.extra_skill_reward["pen_low_air"] = self.extra_skill_reward.get("pen_low_air", 0.0) + pen

            reward = float(reward + bonus)
            self.episode_return += bonus
            if "episode" in info:
                info["episode"]["return_"] = round(self.episode_return, 3)
                info["episode"]["skill_shaping"] = dict(self.extra_skill_reward)

        return obs, reward, done, info
