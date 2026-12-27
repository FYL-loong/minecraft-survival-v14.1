"""Task conditioning from standard observations at macro boundaries."""

import math


def _can_light_or_quarry(state, memory):
    can_light = state["torch"] >= 1 or (
        state["coal"] >= 1 and (state["stick"] >= 1 or state["planks"] >= 2)
    )
    can_quarry = (
        not memory.torch_placed
        and state["torch"] < 1
        and state["coal"] < 1
        and state["wooden_pickaxe"] >= 1
        and state["y"] > 46.0
        and state.get("air", 300.0) >= 295.0
        and state["life"] >= 15.0
        and memory.shaft_depth < 9.0
    )
    return can_light, can_quarry


def survival_subgoal(state, memory, tuned=False):
    ticks = state["ticks"]
    sealed = state["sealed"] >= 1 and state["sky"] < 0.5 and memory.shaft_depth >= 2
    can_light, can_quarry = _can_light_or_quarry(state, memory)
    if tuned:
        a = memory.dig_anchor
        in_shaft = a is not None and math.hypot(state["x"] - a[0], state["z"] - a[2]) <= 1.5 and state["y"] <= a[1] - 1
        sealed = sealed and in_shaft
        both_tools = state["wooden_sword"] >= 1 and state["wooden_pickaxe"] >= 1
        has_any_tool = state["wooden_sword"] >= 1 or state["wooden_pickaxe"] >= 1
        torch_ready = state["torch"] >= 1 or memory.torch_placed >= 1
        if sealed:
            if state["meat"] >= 1 and state["food"] < 20 and not memory.ate_count:
                return "eat"
            if not memory.torch_placed and (can_light or can_quarry) and ticks < 22500:
                return "torch"
            return "survive_day"
        if state["life"] < 12 or ticks >= 8800 or (in_shaft and not state["wooden_pickaxe"]):
            return "survive_day"
        if state["meat"] >= 1 and not memory.ate_count and (state["food"] < 20 or ticks < 8600):
            return "eat"
        if not both_tools and ticks < 6200:
            return "survive_day"
        if not has_any_tool:
            return "survive_day"
        if state["wooden_pickaxe"] >= 1 and not memory.torch_placed and (
            (not torch_ready and ticks < 4800) or (can_light and in_shaft and ticks < 12000)
        ):
            return "torch"
        if state["wooden_sword"] >= 1 and not memory.max_meat and not in_shaft and (torch_ready or ticks >= 4500) and ticks < 8800:
            return "hunt"
        if state["wooden_pickaxe"] >= 1 and not torch_ready and ticks < 8600:
            return "torch"
        return "survive_day"
    if sealed:
        if memory.torch_placed == 0 and can_light and ticks < 12000:
            return "torch"
        return "survive_day"
    if ticks >= 9000 or state["life"] < 12 or memory.dig_anchor is not None:
        return "survive_day"
    if state["meat"] and state["food"] < 20 and not memory.ate_count:
        return "eat"
    if 8000 <= ticks < 8800 and state["wooden_sword"] and not memory.max_meat:
        return "hunt"
    return "torch"


class DuskGuard:
    """Recover a missed shelter deadline using position and confirmed placements."""

    def __init__(self):
        self.anchor = None
        self.last_y = None
        self.stalled = 0

    def action(self, state, memory, previous_macro):
        if state["ticks"] < 10000:
            return None
        x, y, z = state["x"], state["y"], state["z"]
        if self.anchor is None or math.hypot(x - self.anchor[0], z - self.anchor[2]) > 1.5:
            a = memory.dig_anchor
            self.anchor = a if a is not None and math.hypot(x-a[0], z-a[2]) <= 1.5 else (x,y,z)
            self.stalled = 0
        depth = self.anchor[1] - y
        if state["sealed"] and state["sky"] < 0.5 and depth >= 2:
            # Let the network choose lighting, food or holding once in cover.
            return None
        if self.last_y is not None and previous_macro == "dig_down":
            self.stalled = self.stalled + 1 if abs(y - self.last_y) < 0.25 else 0
        self.last_y = y
        if state["wooden_pickaxe"] and state["hand"] != "wooden_pickaxe":
            return "equip_pickaxe"
        if (depth >= 3 or (depth >= 2 and self.stalled >= 3)) and state["dirt"] + state["cobblestone"] >= 1:
            return "seal_above"
        if self.stalled >= 5 and depth < 2 and state["sky"] > 0.5:
            self.stalled = 0
            self.anchor = None
            return "forward_jump"
        return "dig_down"

    def filter_actions(self, state, memory, mask, indices, current_goal=None):
        # Keep a single batch of sticks and a single set of wooden tools.
        if state["stick"] >= 4:
            mask[indices["craft_stick"]] = False
        if state["crafting_table"] or state["table_near"]:
            mask[indices["craft_table"]] = False
        for item, macro in (("wooden_sword", "craft_sword"), ("wooden_pickaxe", "craft_pickaxe")):
            if state[item]:
                mask[indices[macro]] = False
        if getattr(memory, "table_place_fails", 0) >= 2:
            mask[indices["place_table"]] = False

        a = self.anchor if self.anchor is not None else memory.dig_anchor
        in_shaft = a is not None and math.hypot(state["x"] - a[0], state["z"] - a[2]) <= 1.5 and (a[1] - state["y"]) >= 2
        sealed_now = bool(in_shaft and state["sealed"] and state["sky"] < 0.5)

        if not sealed_now and state["life"] >= 12:
            both_tools = state["wooden_sword"] >= 1 and state["wooden_pickaxe"] >= 1
            if not both_tools and state["ticks"] < 8200:
                mask[indices["dig_down"]] = False
                mask[indices["seal_above"]] = False
            elif state["ticks"] < 7600:
                if not (current_goal == "torch" and state["ticks"] >= 4200):
                    mask[indices["dig_down"]] = False
                mask[indices["seal_above"]] = False

        if sealed_now:
            for macro in ("attack", "forward", "forward_jump", "back", "sprint_jump", "seal_above"):
                mask[indices[macro]] = False
            _, can_quarry = _can_light_or_quarry(state, memory)
            if not can_quarry:
                mask[indices["dig_down"]] = False
                mask[indices["chop"]] = False
        elif current_goal == "eat" and state["meat"] >= 1 and state["food"] >= 20:
            for macro in ("noop", "sneak", "dig_down", "seal_above", "chop"):
                mask[indices[macro]] = False
