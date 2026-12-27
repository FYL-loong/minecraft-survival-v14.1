"""Full-Skill Multi-Modal Factored Policy (SkillRouteActor) for Route 3 DAPG.

Key upgrades over the initial 64x64 RouteActor:
1. Native 128x128 RGB IMPALA-ResNet encoder with CoordConv + Foveal (crosshair) &
   Peripheral pooling, enabling crisp perception of animals (cow/pig/sheep/chicken/rabbit),
   tree trunks, surface coal/stone veins, and water hazards.
2. Full v1.2.0 observation vector (67 dims, including sheep/chicken/rabbit meats) +
   25-dim self-maintained episodic skill memory (exact relative bearing/distance to placed
   crafting table & furnace, hunting/eating state, cobble/coal/torch progress, shaft depth) +
   8-step action history embedding + 33-dim legal action mask.
3. 5-Mode Semantic Hierarchical Policy:
   [0] Navigate/Explore | [1] Lumber/Mine | [2] Hunt/Eat | [3] Craft/Place | [4] Shelter/Hold
4. Training-only visual grounding auxiliary heads (crosshair ray classification + visible
   tree/animal/coal presence & relative bearing), zero privileged inputs at inference.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from mc_rl.features import (
    EXTRA_NAMES, MEAT_ITEMS, _task_counts, core_vector_size, pov_array, snapshot, vector_size, vectorize
)
from mc_rl.tasks import TASK_INDEX
from mc_rl.macros import MACROS, MACRO_INDEX, NUM_MACROS, action_mask

POV_SIZE = 128
HISTORY = 8
BASE_VEC_DIM = 67  # vector_size() in v1.2.0
SKILL_CTX_DIM = 25
CONT_DIM = BASE_VEC_DIM + SKILL_CTX_DIM  # 92 continuous scalars
TOTAL_VEC_DIM = CONT_DIM + HISTORY       # 100 total vector entries

# 5 semantic skill modes:
# 0: Navigate / Explore
# 1: Harvest Wood / Mine Stone & Coal
# 2: Hunt Animals / Combat / Eat Meat
# 3: Craft Tools, Table, Torch, Furnace & Place
# 4: Dig Shelter / Seal / Night Hold
MODE_MINE = frozenset(("chop", "equip_pickaxe"))
MODE_HUNT_EAT = frozenset(("attack", "equip_sword", "equip_meat", "eat"))
MODE_CRAFT = frozenset((
    "craft_planks", "craft_stick", "craft_table", "place_table",
    "craft_pickaxe", "craft_sword", "craft_torch", "place_torch",
    "craft_furnace", "place_furnace", "smelt_meat", "use",
))
MODE_SHELTER = frozenset(("dig_down", "seal_above", "sneak", "noop"))

SKILL_GROUPS = tuple(
    1 if name in MODE_MINE else
    2 if name in MODE_HUNT_EAT else
    3 if name in MODE_CRAFT else
    4 if name in MODE_SHELTER else 0
    for name in MACROS
)
NUM_MODES = 5


class SkillMemory:
    """Purely standard-observation episodic memory maintained identically in train & eval."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.recent_macros = []
        self.table_placed = False
        self.table_place_fails = 0
        self.furnace_placed = False
        self.torch_placed = 0
        self.ate_count = 0
        self.dig_anchor = None
        self.shaft_depth = 0.0
        self.max_log = 0.0
        self.max_cobble = 0.0
        self.max_coal = 0.0
        self.max_meat = 0.0

    def update_from_transition(self, prev_state, curr_state, macro_name):
        if prev_state is not None:
            if macro_name == "place_table":
                if curr_state["crafting_table"] < prev_state["crafting_table"]:
                    self.table_placed = True
                    self.table_place_fails = 0
                else:
                    self.table_place_fails += 1
            elif macro_name in ("forward", "forward_jump", "sprint_jump", "back"):
                if math.hypot(curr_state["x"] - prev_state["x"], curr_state["z"] - prev_state["z"]) > 0.3:
                    self.table_place_fails = 0
            if macro_name == "place_furnace" and curr_state["furnace"] < prev_state["furnace"]:
                self.furnace_placed = True
            if macro_name == "place_torch" and curr_state["torch"] < prev_state["torch"]:
                self.torch_placed += 1
            if macro_name == "eat" and (
                curr_state["meat"] < prev_state["meat"] or curr_state["food"] > prev_state["food"]
            ):
                self.ate_count += 1
            if macro_name == "dig_down":
                if self.dig_anchor is None or math.hypot(prev_state["x"] - self.dig_anchor[0], prev_state["z"] - self.dig_anchor[2]) > 2.5:
                    self.dig_anchor = (prev_state["x"], prev_state["y"], prev_state["z"])
                    self.shaft_depth = 0.0
        if self.dig_anchor is not None:
            drift = math.hypot(curr_state["x"] - self.dig_anchor[0], curr_state["z"] - self.dig_anchor[2])
            if drift <= 1.5:
                self.shaft_depth = max(self.shaft_depth, max(0.0, self.dig_anchor[1] - curr_state["y"]))
        self.max_log = max(self.max_log, curr_state.get("log", 0.0))
        self.max_cobble = max(self.max_cobble, curr_state.get("cobblestone", 0.0))
        self.max_coal = max(self.max_coal, curr_state.get("coal", 0.0))
        self.max_meat = max(self.max_meat, curr_state.get("meat", 0.0))
        if macro_name in MACRO_INDEX:
            self.recent_macros = (self.recent_macros + [MACRO_INDEX[macro_name]])[-HISTORY:]


def _rel_bearing_features(state, offset):
    """Convert a (dx, dy, dz) world offset into (sin_rel_yaw, cos_rel_yaw, norm_dist)."""
    if offset is None:
        return 0.0, 0.0, 0.0
    dx, _dy, dz = offset
    dist = math.hypot(dx, dz)
    if dist < 1e-3:
        return 0.0, 1.0, 0.0
    target_yaw = math.degrees(math.atan2(-dx, dz))
    rel = math.radians((target_yaw - state["yaw"] + 180.0) % 360.0 - 180.0)
    return math.sin(rel), math.cos(rel), min(dist, 32.0) / 16.0


def build_skill_vec(state, skill_mem, task_index):
    """Build the 100-dim standard observation vector: [67 base | 25 skill_ctx | 8 history]."""
    raw_base = vectorize(state, task_index)
    base = np.zeros(BASE_VEC_DIM, dtype=np.float32)
    n = min(len(raw_base), BASE_VEC_DIM)
    base[:n] = raw_base[:n]

    t_sin, t_cos, t_dist = _rel_bearing_features(state, state.get("table_offset"))
    f_sin, f_cos, _f_dist = _rel_bearing_features(state, state.get("furnace_offset"))

    in_shaft = 0.0
    shaft_depth = skill_mem.shaft_depth
    if skill_mem.dig_anchor is not None:
        ax, ay, az = skill_mem.dig_anchor
        if math.hypot(state["x"] - ax, state["z"] - az) <= 1.5 and state["y"] <= ay - 0.8:
            in_shaft = 1.0

    hand = state.get("hand", "air")
    ticks = state.get("ticks", 0.0)
    ctx = np.array([
        # Wood & table chain (9)
        min(state.get("log", 0.0), 6.0) / 4.0,
        min(state.get("planks", 0.0), 16.0) / 8.0,
        min(state.get("stick", 0.0), 8.0) / 4.0,
        1.0 if state.get("crafting_table", 0.0) >= 1 else 0.0,
        1.0 if (skill_mem.table_placed or state.get("table_offset") is not None) else 0.0,
        float(state.get("table_near", 0.0)),
        t_sin,
        t_cos,
        t_dist,
        # Tool state (5)
        1.0 if state.get("wooden_sword", 0.0) >= 1 else 0.0,
        1.0 if state.get("wooden_pickaxe", 0.0) >= 1 else 0.0,
        1.0 if hand == "wooden_sword" else 0.0,
        1.0 if hand == "wooden_pickaxe" else 0.0,
        1.0 if hand in MEAT_ITEMS else 0.0,
        # Hunting & eating progress (5)
        min(state.get("meat", 0.0), 4.0) / 2.0,
        min(state.get("raw_meat", 0.0), 4.0) / 2.0,
        min(state.get("cooked", 0.0), 4.0) / 2.0,
        1.0 if (state.get("meat", 0.0) >= 1 and state.get("food", 20.0) < 20.0) else 0.0,
        1.0 if skill_mem.ate_count >= 1 else 0.0,
        # Mining, torch & shelter progress (6)
        min(state.get("cobblestone", 0.0), 8.0) / 4.0,
        min(state.get("coal", 0.0), 4.0) / 2.0,
        1.0 if state.get("torch", 0.0) >= 1 else 0.0,
        1.0 if skill_mem.torch_placed >= 1 else 0.0,
        in_shaft,
        min(shaft_depth, 6.0) / 3.0 if ticks >= 0 else 0.0,
    ], dtype=np.float32)

    pad = [NUM_MACROS] * (HISTORY - len(skill_mem.recent_macros))
    hist = np.asarray(pad + list(skill_mem.recent_macros[-HISTORY:]), dtype=np.float32)
    return np.concatenate((base, ctx, hist))


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        groups = 8 if channels % 8 == 0 else 4
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.block(x)


class SkillPovEncoder(nn.Module):
    """128x128 RGB IMPALA-ResNet encoder with CoordConv + Foveal/Peripheral pooling + optional 32x32 HiRes Fovea."""

    def __init__(self, out_dim=256, hi_fovea=False):
        super().__init__()
        self.hi_fovea = bool(hi_fovea)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),  # 64x64
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),                 # 32x32
            ResBlock(32),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),  # 16x16
            ResBlock(64),
            ResBlock(64),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),  # 8x8
            ResBlock(96),
            ResBlock(96),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
        )
        # CoordConv grid for 8x8 spatial map
        ys = torch.linspace(-1.0, 1.0, 8).view(1, 1, 8, 1).expand(1, 1, 8, 8)
        xs = torch.linspace(-1.0, 1.0, 8).view(1, 1, 1, 8).expand(1, 1, 8, 8)
        self.register_buffer("coords", torch.cat((xs, ys), dim=1), persistent=False)

        # Readout:
        # - Foveal center 4x4 of (96+2)=98 ch -> pooled 2x2 = 392
        # - Global 3x3 AvgPool + 3x3 MaxPool of 98 ch -> 2 * 98 * 9 = 1764 -> reduced via 1x1 conv first!
        self.reduce = nn.Sequential(
            nn.Conv2d(98, 48, kernel_size=1),
            nn.SiLU(),
        )
        if self.hi_fovea:
            self.fovea_hi = nn.Sequential(
                nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 16x16
                nn.GroupNorm(8, 24),
                nn.SiLU(),
                ResBlock(24),
                nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1, bias=False),  # 8x8
                nn.GroupNorm(8, 32),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((2, 2)),
                nn.Flatten(1),
            )
        else:
            self.fovea_hi = None
        # Foveal 4x4 (center) -> 2x2 avg = 48*4 = 192
        # Peripheral 4x4 avg + 4x4 max = 48*16*2 = 1536 -> total 1728 (+128 if hi_fovea) -> 256
        in_features = 48 * 4 + 48 * 16 * 2 + (128 if self.hi_fovea else 0)
        self.proj = nn.Sequential(
            nn.Linear(in_features, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, pov):
        x_in = pov.movedim(-1, 1).float() / 255.0
        if x_in.shape[-2:] != (POV_SIZE, POV_SIZE):
            x_in = F.interpolate(x_in, size=(POV_SIZE, POV_SIZE), mode="bilinear", align_corners=False)
        x = self.stem(x_in)
        x = self.stage2(x)
        x = self.stage3(x)  # [B, 96, 8, 8]
        coords = self.coords.expand(x.shape[0], -1, -1, -1)
        x = self.reduce(torch.cat((x, coords), dim=1))  # [B, 48, 8, 8]
        fovea = F.adaptive_avg_pool2d(x[:, :, 2:6, 2:6], (2, 2)).flatten(1)
        periph_avg = F.adaptive_avg_pool2d(x, (4, 4)).flatten(1)
        periph_max = F.adaptive_max_pool2d(x, (4, 4)).flatten(1)
        feats = [fovea, periph_avg, periph_max]
        if self.fovea_hi is not None:
            feats.append(self.fovea_hi(x_in[:, :, 48:80, 48:80]))
        return self.proj(torch.cat(feats, dim=-1))


class SkillTaskHead(nn.Module):
    """Task-domain specific residual actor-critic head (survive | torch/tools | hunt/eat)."""

    def __init__(self, factored=True):
        super().__init__()
        self.factored = bool(factored)
        self.trunk_res = nn.Sequential(
            nn.Linear(320, 320),
            nn.LayerNorm(320),
            nn.SiLU(),
            nn.Linear(320, 320),
        )
        self.trunk_act = nn.SiLU()
        self.mode = nn.Linear(320, NUM_MODES) if self.factored else None
        self.pi = nn.Linear(320, NUM_MACROS)
        self.v = nn.Linear(320, 1)

    def features(self, h0):
        return self.trunk_act(h0 + self.trunk_res(h0))


class SpatialResidual(nn.Module):
    """Preserve the 8x8 spatial map through a wider residual stage."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(96, 192, 1, bias=False), ResBlock(192), ResBlock(192),
            nn.GroupNorm(8, 192), nn.SiLU(), nn.Conv2d(192, 96, 1, bias=False))
    def forward(self, x):
        return x + self.body(x)

class ContextBlock(nn.Module):
    """Mix the RGB summary, inventory and action history before splitting the three heads."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(320), nn.Linear(320, 1280), nn.GLU(),
                                 nn.Dropout(0.08), nn.Linear(640, 320))
    def forward(self, x):
        return x + self.net(x)


class SkillRouteActor(nn.Module):
    arch = "skill-route-v1"
    pov_size = POV_SIZE

    def __init__(self, factored=True, multi_head=False, hi_fovea=False, aux_feedback=False, expanded=False):
        super().__init__()
        self.factored = bool(factored)
        self.multi_head = bool(multi_head)
        self.hi_fovea = bool(hi_fovea)
        self.aux_feedback = bool(aux_feedback)
        self.vec_dim = TOTAL_VEC_DIM
        self.num_actions = NUM_MACROS

        self.pov = SkillPovEncoder(out_dim=256, hi_fovea=self.hi_fovea)
        self.action_emb = nn.Embedding(NUM_MACROS + 1, 16)
        self.public = nn.Sequential(
            nn.Linear(CONT_DIM + 16 * HISTORY + NUM_MACROS, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
        )
        trunk_in_dim = 256 + 160 + (12 if self.aux_feedback else 0)
        trunk_layers = [
            nn.Linear(trunk_in_dim, 320),
            nn.LayerNorm(320),
            nn.SiLU(),
        ]
        if self.aux_feedback:
            trunk_layers.append(nn.Dropout(0.12))
        self.trunk_in = nn.Sequential(*trunk_layers)

        if self.multi_head:
            # 3 domain heads: [0] survive/shelter, [1] torch/tools/cook, [2] hunt/eat
            self.heads = nn.ModuleList([SkillTaskHead(factored=self.factored) for _ in range(3)])
            self.trunk_res = None
            self.trunk_act = None
            self.mode = None
            self.pi = None
            self.v = None
        else:
            self.heads = None
            self.trunk_res = nn.Sequential(
                nn.Linear(320, 320),
                nn.LayerNorm(320),
                nn.SiLU(),
                nn.Linear(320, 320),
            )
            self.trunk_act = nn.SiLU()
            self.mode = nn.Linear(320, NUM_MODES) if self.factored else None
            self.pi = nn.Linear(320, NUM_MACROS)
            self.v = nn.Linear(320, 1)

        self.expanded = bool(expanded)
        if expanded:
            assert self.multi_head and self.hi_fovea
            self.pov.stage3.add_module("spatial", SpatialResidual())
            self.trunk_in.add_module("context1", ContextBlock())
            self.trunk_in.add_module("context2", ContextBlock())
            for head in self.heads:
                head.trunk_res = nn.Sequential(nn.Linear(320, 1024), nn.LayerNorm(1024),
                                               nn.SiLU(), nn.Linear(1024, 320))

        # Training-only auxiliary visual grounding heads (on 256-d visual embedding)
        self.aux_ray = nn.Linear(256, 6)      # 6-way crosshair target type
        self.aux_compass = nn.Linear(256, 6)  # [has_log, has_animal, has_coal, sin_log, sin_animal, sin_coal]

        n_core, n_ext = _task_counts()
        core_sz = core_vector_size()
        self.core_start = core_sz - n_core
        self.core_end = core_sz
        self.ext_start = core_sz + len(EXTRA_NAMES)
        self.ext_end = self.ext_start + n_ext
        t2h = [0] * (n_core + n_ext)
        for name in ("tools", "torch", "cook"):
            if name in TASK_INDEX:
                t2h[TASK_INDEX[name]] = 1
        for name in ("hunt", "eat"):
            if name in TASK_INDEX:
                t2h[TASK_INDEX[name]] = 2
        self.register_buffer("task_to_head", torch.tensor(t2h, dtype=torch.long))
        self._cached_head_ids = None

        self.register_buffer("group_index", torch.tensor(SKILL_GROUPS, dtype=torch.long))
        self.register_buffer(
            "in_group",
            self.group_index.unsqueeze(0) == torch.arange(NUM_MODES, dtype=torch.long).unsqueeze(1),
        )

    def config(self):
        return {
            "arch": self.arch,
            "expanded": self.expanded,
            "factored": self.factored,
            "multi_head": self.multi_head,
            "hi_fovea": self.hi_fovea,
            "aux_feedback": self.aux_feedback,
            "pov_size": self.pov_size,
        }

    def head_ids_from_vec(self, vec):
        core_oh = vec[:, self.core_start:self.core_end]
        ext_oh = vec[:, self.ext_start:self.ext_end]
        task_oh = torch.cat((core_oh, ext_oh), dim=-1)
        task_id = task_oh.argmax(dim=-1)
        return self.task_to_head[task_id]

    def encode(self, observations):
        vec = observations["vec"]
        mask = observations["mask"]
        vis = self.pov(observations["pov"])
        cont = vec[:, :CONT_DIM]
        hist_ids = vec[:, CONT_DIM:CONT_DIM + HISTORY].long().clamp(0, NUM_MACROS)
        hist_feat = self.action_emb(hist_ids).flatten(1)
        pub = self.public(torch.cat((cont, hist_feat, mask.float()), dim=-1))
        if self.aux_feedback:
            ray_probs = self.aux_ray(vis).detach().softmax(dim=-1)
            raw_comp = self.aux_compass(vis).detach()
            comp_feats = torch.cat((raw_comp[:, :3].sigmoid(), raw_comp[:, 3:6].tanh()), dim=-1)
            trunk_inp = torch.cat((vis, pub, ray_probs, comp_feats), dim=-1)
        else:
            trunk_inp = torch.cat((vis, pub), dim=-1)
        h0 = self.trunk_in(trunk_inp)
        if self.multi_head:
            self._cached_head_ids = self.head_ids_from_vec(vec)
            return h0, vis
        h = self.trunk_act(h0 + self.trunk_res(h0))
        return h, vis

    def _head_logits_and_modes(self, head, h0_sub, mask_sub):
        h = head.features(h0_sub)
        allowed = self.in_group.unsqueeze(0) & mask_sub.unsqueeze(1)
        mode_valid = allowed.any(-1)
        m_logits = head.mode(h).masked_fill(~mode_valid, -1e8) if head.mode is not None else None
        raw_scores = head.pi(h).masked_fill(~mask_sub, -1e8)
        if m_logits is None:
            return raw_scores, None, head.v(h).squeeze(-1)
        mode_logp = m_logits.log_softmax(-1)
        act_given_mode = raw_scores.unsqueeze(1).masked_fill(~allowed, -1e8).log_softmax(-1)
        cond_logp = act_given_mode.masked_fill(~allowed, 0.0).sum(1)
        logits = (cond_logp + mode_logp.index_select(1, self.group_index)).masked_fill(~mask_sub, -1e8)
        return logits, m_logits, head.v(h).squeeze(-1)

    def mode_logits(self, h, mask, head_ids=None):
        if not self.multi_head:
            allowed = self.in_group.unsqueeze(0) & mask.unsqueeze(1)
            mode_valid = allowed.any(-1)
            return self.mode(h).masked_fill(~mode_valid, -1e8), allowed
        hids = self._cached_head_ids if head_ids is None else head_ids
        out = h.new_full((h.shape[0], NUM_MODES), -1e8)
        allowed = self.in_group.unsqueeze(0) & mask.unsqueeze(1)
        for hid in range(3):
            sel = hids == hid
            if sel.any():
                h_sub = self.heads[hid].features(h[sel])
                mode_valid = allowed[sel].any(-1)
                out[sel] = self.heads[hid].mode(h_sub).masked_fill(~mode_valid, -1e8)
        return out, allowed

    def logits_from_features(self, h, mask, head_ids=None):
        if not self.multi_head:
            raw_scores = self.pi(h).masked_fill(~mask, -1e8)
            if self.mode is None:
                return raw_scores
            m_logits, allowed = self.mode_logits(h, mask)
            mode_logp = m_logits.log_softmax(-1)
            act_given_mode = raw_scores.unsqueeze(1).masked_fill(~allowed, -1e8).log_softmax(-1)
            cond_logp = act_given_mode.masked_fill(~allowed, 0.0).sum(1)
            return (cond_logp + mode_logp.index_select(1, self.group_index)).masked_fill(~mask, -1e8)
        hids = self._cached_head_ids if head_ids is None else head_ids
        out = h.new_full((h.shape[0], NUM_MACROS), -1e8)
        for hid in range(3):
            sel = hids == hid
            if sel.any():
                logits_sub, _, _ = self._head_logits_and_modes(self.heads[hid], h[sel], mask[sel])
                out[sel] = logits_sub
        return out

    def forward(self, observations):
        h, _vis = self.encode(observations)
        if not self.multi_head:
            return self.logits_from_features(h, observations["mask"]), self.v(h).squeeze(-1)
        hids = self.head_ids_from_vec(observations["vec"])
        mask = observations["mask"]
        logits_out = h.new_full((h.shape[0], NUM_MACROS), -1e8)
        val_out = h.new_zeros((h.shape[0],))
        for hid in range(3):
            sel = hids == hid
            if sel.any():
                l_sub, _, v_sub = self._head_logits_and_modes(self.heads[hid], h[sel], mask[sel])
                logits_out[sel] = l_sub
                val_out[sel] = v_sub
        return logits_out, val_out

    def value_only(self, observations):
        with torch.no_grad():
            h, _vis = self.encode(observations)
        if not self.multi_head:
            return self.v(h).squeeze(-1)
        hids = self.head_ids_from_vec(observations["vec"])
        val_out = h.new_zeros((h.shape[0],))
        for hid in range(3):
            sel = hids == hid
            if sel.any():
                h_sub = self.heads[hid].features(h[sel])
                val_out[sel] = self.heads[hid].v(h_sub).squeeze(-1)
        return val_out

    def act(self, observations, deterministic=False, temperature=1.0):
        logits, value = self(observations)
        if deterministic or temperature <= 0.0:
            chosen = logits.argmax(-1)
            dist = Categorical(logits=logits)
            return chosen, dist.log_prob(chosen), value
        scaled = (logits / float(temperature)).masked_fill(~observations["mask"], -1e8)
        dist = Categorical(logits=scaled)
        chosen = dist.sample()
        raw_dist = Categorical(logits=logits)
        return chosen, raw_dist.log_prob(chosen), value


def _sanitize_extra(extra):
    if not extra:
        return {}
    return json.loads(json.dumps(extra, default=lambda o: float(o) if hasattr(o, "item") else str(o)))


def save_skill_checkpoint(path, model, extra=None, state_dict=None):
    import os
    import tempfile

    path = str(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    sd = state_dict if state_dict is not None else model.state_dict()
    cpu_sd = {k: v.detach().cpu() for k, v in sd.items()}
    payload = {
        "config": model.config(),
        "state_dict": cpu_sd,
        "extra": _sanitize_extra(extra),
    }
    fd, tmp = tempfile.mkstemp(prefix="skill_ckpt_", suffix=".pt", dir=os.path.dirname(path) or ".")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_skill_checkpoint(path, device="cpu"):
    data = torch.load(str(path), map_location=device, weights_only=True)
    cfg = data["config"]
    if cfg.get("arch") != SkillRouteActor.arch:
        raise ValueError(f"Unexpected checkpoint arch: {cfg}")
    model = SkillRouteActor(
        factored=cfg.get("factored", True),
        multi_head=cfg.get("multi_head", False),
        hi_fovea=cfg.get("hi_fovea", False),
        aux_feedback=cfg.get("aux_feedback", False),
        expanded=cfg.get("expanded", False),
    ).to(device)
    model.load_state_dict(data["state_dict"])
    return model, data.get("extra", {})


def upgrade_v1_to_v2(v1_ckpt_path, out_path=None, device="cpu"):
    """Hot-migrate a v1 SkillRouteActor checkpoint into v2 (hi_fovea=True, aux_feedback=True)."""
    data = torch.load(str(v1_ckpt_path), map_location=device, weights_only=True)
    cfg = data["config"]
    v1_sd = data["state_dict"]
    v2 = SkillRouteActor(
        factored=cfg.get("factored", True),
        multi_head=cfg.get("multi_head", False),
        hi_fovea=True,
        aux_feedback=True,
    ).to(device)
    v2_sd = v2.state_dict()
    with torch.no_grad():
        for k, tensor in v2_sd.items():
            if k in v1_sd and v1_sd[k].shape == tensor.shape:
                tensor.copy_(v1_sd[k])
            elif k == "pov.proj.0.weight" and k in v1_sd:
                old_in = v1_sd[k].shape[1]
                tensor[:, :old_in].copy_(v1_sd[k])
                tensor[:, old_in:].normal_(0.0, 1e-3)
            elif k == "trunk_in.0.weight" and k in v1_sd:
                old_in = v1_sd[k].shape[1]
                tensor[:, :old_in].copy_(v1_sd[k])
                tensor[:, old_in:].normal_(0.0, 1e-3)
    v2.load_state_dict(v2_sd)
    if out_path is not None:
        save_skill_checkpoint(out_path, v2, extra={"upgraded_from": str(v1_ckpt_path)})
    return v2
