"""Submission-time manager. No privileged data, seed, training teacher or access to the simulator."""
from collections import Counter
import math

import numpy as np
import torch

from mc_rl.agents import MacroAgent, TURN_MACROS
from mc_rl.expedition import DUSK, goal, kit, restrict, shelter_time
from mc_rl.features import MEAT_ITEMS, pov_array
from mc_rl.macros import expand_field, MACROS, MACRO_INDEX as I, action_mask
from mc_rl.models import to_tensors
from mc_rl.skill_model import POV_SIZE, SkillMemory, build_skill_vec
from mc_rl.tasks import TASK_INDEX
from timber.focus import ReachFocus as Focus
from hunt.pursuit import Pursuit


def camera(pitch, yaw):
    return {"camera": np.array([pitch, yaw], dtype=np.float32)}


class FullSkillAgent(MacroAgent):
    def __init__(self, model, temperature=.35, seed=844, ablation="full"):
        self.model = model.eval()
        self.base_seed = seed
        self.temperature = temperature
        self.ablation = ablation
        self.rng = torch.Generator(device="cpu")
        super().__init__(task="survive_day", pov_size=(POV_SIZE, POV_SIZE))

    def reset(self):
        super().reset()
        self.rng.manual_seed(self.base_seed)
        self.skill_mem = SkillMemory()
        self.focus = Focus() if self.ablation not in ('uniform','no_focus') else None
        self.pursuit = Pursuit() if self.ablation not in ('uniform','no_hunt') else None
        self.current_goal = self.last_controller = "survive_day"
        self.controllers = Counter()
        self.rescue_macros = self.water_streak = 0
        self.last_water_tick = -500
        self.swim_origin = None
        self.seal_failures = 0
        self.stationary = self.stalled = self.wall_count = self.swings = 0
        self.kit_fails = self.light_tries = self.seal_tries = 0
        self.finished_mining = self.sheltering = False
        self.wall_levels = Counter()
        self.custom = None
        self.policy_calls = 0
        self.alternations = self.wood_turns = 0
        self.wood_last_turn = 0

    def plan(self, name, state, repeat):
        self.controllers[self.last_controller] += 1
        if self.custom is not None:
            assert repeat == 1, "The exact camera controller requires the standard repeat=1"
            steps, self.custom = self.custom, None
            return steps
        return self._emit(expand_field(name, state, 8), repeat)

    def should_interrupt(self, observation, state):
        if state['air'] < 270 and self.last_controller != "water": return True
        return (state['life'] < self.mem.last_life - .5 and self.last_controller in
                ("wood","track","survey","travel","wall","mine","rest"))

    def _run(self, controller, name, steps=None):
        self.last_controller, self.custom = controller, steps
        return name

    def _policy(self, rgb, s, allowed=None):
        mask = restrict(action_mask(s).copy(), s, self.skill_mem)
        if allowed is not None:
            sub = np.zeros_like(mask)
            sub[[I[a] for a in allowed]] = True
            if (mask & sub).any(): mask &= sub
        if self.stationary >= 6 and not allowed:
            for a in (*TURN_MACROS,"look_up","look_down","look_level"):
                mask[I[a]] = False
        if not allowed and len(self.macros)>=2:
            a,b = self.macros[-2:]
            if a in TURN_MACROS and b in TURN_MACROS and a.split('_')[1]!=b.split('_')[1]:
                # Evidence of a left/right cycle. Advance or change elevation before turning again.
                for tm in TURN_MACROS: mask[I[tm]]=False
        if not mask.any(): raise ValueError('Empty action set')
        self.policy_calls += 1
        if self.ablation in ("uniform", "uniform_actor"):
            ids = np.flatnonzero(mask)
            return MACROS[ids[int(torch.randint(len(ids),(1,),generator=self.rng))]]
        v = build_skill_vec(s, self.skill_mem, TASK_INDEX[self.current_goal])
        obs = to_tensors(dict(vec=v[None],pov=rgb[None],mask=mask[None]),"cpu")
        with torch.inference_mode():
            logits, _ = self.model(obs)
            temp = self.temperature if self.current_goal != 'hunt' else max(.48,self.temperature)
            # Replay the v11 proposal at the identical RNG state without advancing it.
            before=getattr(self.model,'prev_logits',logits)
            shadow=torch.Generator(device='cpu')
            shadow.set_state(self.rng.get_state())
            if temp <= 0:
                original=int(before.argmax(-1).item())
            else:
                dist=(before/temp).masked_fill(~obs['mask'],-1.e8).softmax(-1)
                original=int(torch.multinomial(dist,1,generator=shadow).item())
            if temp <= 0: idx = logits.argmax(-1)
            else:
                probs = (logits/temp).masked_fill(~obs['mask'],-1.e8).softmax(-1)
                idx = torch.multinomial(probs,1,generator=self.rng)
        self._atlas_choice=None
        if hasattr(self.model,'resampled') and int(idx.item())!=original:
            self.model.resampled+=1
            self._atlas_choice=int(idx.item())
        return MACROS[int(idx.item())]

    def _craft(self, rgb, s):
        # Only commit after sufficient timber. Three logs leave one stick for a torch.
        if kit(s): return None
        started = s['planks'] or s['stick'] or s['crafting_table'] or s['table_near']
        if not started and s['log'] < (2 if s['ticks'] >= 8500 else 3): return None
        if self.kit_fails >= 6: return None
        if s['log']: return self._run("recipe","craft_planks")
        if not s['stick'] and s['planks']>=2: return self._run("recipe","craft_stick")
        if not s['table_near'] and not s['crafting_table'] and s['planks']>=4:
            return self._run("recipe","craft_table")
        if s['crafting_table']:
            fails = self.skill_mem.table_place_fails
            if fails and fails % 3 == 0:
                self.skill_mem.table_place_fails = 0
                return self._run("table_recover","back")
            return self._run("recipe","place_table")
        options = [m for m in ('craft_pickaxe','craft_sword') if
                   restrict(action_mask(s), s, self.skill_mem)[I[m]]]
        if options:
            if self.kit_fails >= 2:
                # Search nearby visible faces if placement differed from our remembered center.
                turn = (45, -90, 135, -180)[self.kit_fails-2]
                name = options[0]
                item = 'wooden_pickaxe' if name=='craft_pickaxe' else 'wooden_sword'
                return self._run('table_recover',name,[camera(38-s['pitch'],turn)]+[{}]*4+[{'nearbyCraft':item}]+[{}]*7)
            return self._run("recipe", self._policy(rgb,s,options) if len(options)>1 else options[0])
        return None

    def _light(self, s):
        if self.skill_mem.torch_placed or self.light_tries >= 10: return None
        if s['torch']:
            self.light_tries += 1
            return self._run("light","place_torch")
        if s['coal'] and s['stick']:
            self.light_tries += 1
            return self._run("light","craft_torch")
        if s['coal'] and s['planks'] >= 2: return self._run("light","craft_stick")
        return None

    def _shaft(self, rgb, s):
        m = self.skill_mem
        if not self.sheltering:
            self.sheltering = True
            if m.dig_anchor and math.hypot(s['x']-m.dig_anchor[0],s['z']-m.dig_anchor[2])>1.5:
                m.dig_anchor, m.shaft_depth = None, 0
                self.seal_tries = self.seal_failures = self.stalled = 0
            return self._run("settle","sneak",[{'sneak':1}]*10)
        depth = m.shaft_depth
        a = m.dig_anchor
        inside = a and math.hypot(s['x']-a[0],s['z']-a[2])<=1.5 and s['y']<=a[1]-1
        covered = bool(inside and depth>=2 and s['sealed'] and s['sky']<.5)
        pick = s['wooden_pickaxe']>0
        if not covered:
            self.rescue_macros += 1
            if depth >= 10 and not s['sky'] and self.seal_failures>=12:
                # Never keep digging to the bottom just because placement keeps failing.
                return self._run('roof_recovery','sneak',[{'sneak':1}]*60)
            if pick and s['hand']!='wooden_pickaxe': return self._run("shelter","equip_pickaxe")
            if (depth>=3 or (depth>=2 and self.stalled>=2)) and s['dirt']+s['cobblestone'] and self.seal_tries<6:
                self.seal_tries+=1
                self.seal_failures+=1
                return self._run("roof","seal_above")
            if self.stalled >= 4 and depth<2:
                self.stalled = self.seal_tries = 0
                m.dig_anchor, m.shaft_depth = None, 0
                return self._run("relocate","forward_jump",[camera(-s['pitch'],57)]+[{'forward':1,'jump':1}]*9+[{}]*5)
            self.seal_tries = 0
            return self._run("shelter","dig_down")

        # Mine from cover. Probe one wall block at a time at staggered depths.
        # Stop on light confirmation, a large fall, low health, lost tool, or a finite work budget.
        if (not pick or m.torch_placed or s['y']<=34 or s['life']<13 or s['food']<=5
            or s['ticks']>=18500 or self.stalled>=4 or self.swings>=55 or depth>=34):
            self.finished_mining = True
        if self.finished_mining:
            return self._run("rest","sneak",[{'sneak':1}]*80)
        if s['hand']!='wooden_pickaxe': return self._run("mine","equip_pickaxe")
        level = int(round(depth))
        self.current_goal='torch'
        need_side = 5<=level and self.wall_levels[level]<2
        dig = not need_side
        if need_side and self.wall_levels[level]==1:
            dig = self._policy(rgb,s,['dig_down','chop'])=='dig_down'
        self.swings += 1
        if dig:
            return self._run("mine","dig_down",[camera(89-s['pitch'],0),{},{}]+[{'attack':1}]*52+[{}]*8)
        j = self.wall_levels[level]
        self.wall_levels[level]+=1
        self.wall_count+=1
        yaw = (90*((level+2*j)%4)-s['yaw']+180)%360-180
        return self._run("wall","chop",[camera(-s['pitch'],yaw),{},{}]+[{'attack':1}]*52+[{}]*8)

    def choose(self, observation, s):
        rgb = pov_array(observation,POV_SIZE)
        m = self.skill_mem
        p = self.prev_state
        if p is not None:
            m.update_from_transition(p,s,self.pending)
            if self.pending=='dig_down':
                self.stalled = self.stalled+1 if abs(s['y']-p['y'])<.25 else 0
                if p['y']-s['y']>4: self.finished_mining = True
            if self.pending in ('craft_sword','craft_pickaxe'):
                self.kit_fails = self.kit_fails+1 if s['planks']==p['planks'] else 0
            if self.pending in (*TURN_MACROS,'look_up','look_down','look_level'):
                self.stationary+=1
            else: self.stationary=0
        s['table_place_fails'] = m.table_place_fails
        self.current_goal = goal(s,m)
        # Air can refill for a single frame while bobbing. Keep swimming until a dry interval.
        if s['air'] < 290:
            self.last_water_tick = s['ticks']
        if s['ticks'] - self.last_water_tick < 65:
            self.safety_actions += 1
            self.water_streak += 1
            if self.swim_origin is None: self.swim_origin = (s['x'],s['z'])
            turn = 0
            if self.water_streak%5==0:
                dx,dz = s['x']-self.swim_origin[0], s['z']-self.swim_origin[1]
                if math.hypot(dx,dz)<1.8:
                    turn = 109
                    # If swimming in place in a flooded shaft, build a step below the feet.
                    if self.water_streak%15==0 and (s['dirt'] or s['cobblestone']) and s['air']>140:
                        material='dirt' if s['dirt'] else 'cobblestone'
                        return self._run("water","forward_jump",
                            [dict(camera(88-s['pitch'],0),jump=1)]+[{'jump':1}]*4+
                            [{'jump':1,'place':material}]+[{'jump':1}]*5)
                self.swim_origin = (s['x'],s['z'])
            self.sheltering = False
            return self._run("water","forward_jump",[dict(camera(-s['pitch'],turn), jump=1,forward=1)]+[{'jump':1,'forward':1}]*9)
        self.swim_origin=None
        self.water_streak=0
        if self.current_goal=='eat':
            return self._run('meal','eat' if s['hand'] in MEAT_ITEMS and s.get(s['hand']) else 'equip_meat')
        light=self._light(s)
        if light: return light
        if self.sheltering or shelter_time(s):
            return self._shaft(rgb,s)
        action = self._craft(rgb,s)
        if action: return action
        if self.current_goal=='hunt':
            if s['hand']!='wooden_sword': return self._run('travel','equip_sword')
            if self.pursuit:
                found = self.pursuit.act(rgb,s)
                if found: return self._run("track",*found)
            if abs(s['pitch'])>24: return self._run("survey","look_level")
            if s['stuck']>=6: return self._run("travel","forward_jump",[camera(-s['pitch'],68)]+[{'forward':1,'jump':1}]*13)
            # Leave time to see targets. Sprint only to build an appetite after a pickup.
            if s['meat'] and s['food']>=20 and not m.ate_count: return self._run("travel","sprint_jump")
            allowed = ["forward","forward_jump","turn_left","turn_right","turn_left_big","turn_right_big"]
            if s['stuck'] >= 3: allowed = ['forward_jump','forward']
            choice = self._policy(rgb,s,allowed)
            return self._run("survey",choice)
        proposed = self._policy(rgb,s)
        answer = self.focus.act(rgb,s,proposed) if self.focus else None
        name = answer[0] if answer else proposed
        if name in TURN_MACROS:
            sign = 1 if 'right' in name else -1
            self.wood_turns+=1
            self.alternations+=int(self.wood_last_turn==-sign)
            self.wood_last_turn=sign
        if answer: return self._run("wood",*answer)
        if proposed=="chop" and len(self.macros)>=2 and self.macros[-2:]==["chop","chop"]:
            return self._run("unstick","forward_jump",[camera(-s['pitch'],35)]+[{'forward':1,'jump':1}]*9)
        return self._run("actor",proposed)
