"""Public-observation Harvest controller. Frozen v13 actor plus closed-loop safeguards."""
from collections import Counter
import math
import numpy as np
from mc_rl.field_agent import camera
from passage.skills import Commit
from wood.focus import _aim, _turn, X, Y, DIST
from surface import water_ahead, angular_error
from prospect.hazards import hazard
from horizon.pickup import orange_pool
from quarry.support import open_view
from field14_config import OPENING_SCALE


def column(scores, area, prob):
    # Require vertical continuity. An isolated high pixel on the ground is insufficient.
    vertical = (scores[:-4] + scores[1:-3] + scores[2:-2] +
                scores[3:-1] + scores[4:]) / 5.
    vertical = np.pad(vertical, ((2, 2), (0, 0)))
    keep = ((vertical > .53) & (area > .42) & (scores > .59) &
            (Y >= 3) & (Y <= 18) & (prob[1] + prob[2] > .78))
    if not keep.any():
        return None
    rank = vertical + .5*area + .4*prob[2] - .013*DIST
    return np.unravel_index(np.where(keep, rank, -np.inf).argmax(), rank.shape)


class TrunkFocus(Commit):
    def __init__(self, stats):
        super().__init__()
        self.stats = stats
        self.attempt = None
        self.misses = 0
        self.lock_steps = 0
        self.lock_until = 0
        self.scan_at = 540

    def observe_cut(self, s):
        if s['log'] > self.last_log:
            self.attempt = None
            self.misses = self.lock_steps = self.lock_until = 0
        if self.attempt is None:
            return
        start, logs = self.attempt
        if s['ticks'] - start >= 85:  # allow the follow-up pickup walk
            if s['log'] <= logs:
                self.misses += 1
                self.stats['missed_pickup'] += 1
            self.attempt = None

    def escape_patch(self, s):
        self._release(s['ticks'])
        self.advances = self.lock_steps = self.misses = 0
        self.origin = None
        self.lock_until = 0
        self.stats['reacquire'] += 1
        # Recheck the new view before moving. Parent terrain checks remain active.
        angle = 78. if self.stats['reacquire'] % 2 else -102.
        return _turn(4. - s['pitch'], angle)

    def act(self, rgb, s, proposed):
        self.observe_cut(s)
        answer = super().act(rgb, s, proposed)
        t, pitch = s['ticks'], s['pitch']
        if (s['air'] < 299 or s['life'] < 13 or s['food'] <= 6 or s['log'] >= 3
                or proposed.startswith(('craft_', 'place_', 'equip_'))):
            return answer
        cutting = (answer[0] if answer else proposed) == 'chop'
        if self.misses >= 2 and t-self.gain_tick > 200:
            return self.escape_patch(s)
        if cutting:
            self._scores(rgb)
            _, support, prob = self.reach_data
            low = prob[2,12,12] < .38 or support[12,12] < .32
            if (t-self.gain_tick > 185 and
                    ((pitch > 36 and (low or self.misses or pitch > 56))
                     or (self.misses and low) or (low and t < self.retry_at))):
                self.stats['cut_veto'] += 1
                return self.escape_patch(s)
            self.attempt = (t, s['log'])
            self.stats['cut_intent'] += 1
            return answer
        if (s['log'] or t < 160 or t < self.retry_at or self.holding or self.walked
                or t-self.strike_tick <= 115 or abs(pitch) > 28 or s['light'] < 8
                or self.aim_count or s['stuck'] >= 3 or abs(s['y']-round(s['y']))>.045):
            return answer
        if t > self.lock_until:
            self.lock_steps = 0
        if self.lock_steps >= 4 or hazard(rgb) or orange_pool(rgb) or water_ahead(rgb):
            return answer
        self._scores(rgb)
        pos = column(*self.reach_data)
        if pos is not None:
            y, x = pos
            if not self.lock_steps:
                self.lock_until = t+48
            self.lock_steps += 1
            if abs(x-12) >= 2 or abs(y-12) >= 3:
                self.stats['column_turn'] += 1
                self.aim_count = 1
                return _aim(pitch, y, x)
            self.stats['column_step'] += 1
            self.advances = min(3, self.advances+1)
            return 'forward', [{'forward':1}]*5 + [{'sneak':1}]*3
        # Only change course when green is clearly better on one side.
        if t >= self.scan_at and t-self.progress > 500:
            self.scan_at = t+175
            r,g,b = rgb[23:82,:126].astype(np.float32).transpose(2,0,1)
            veg = (g>r*1.13)&(g>b*1.18)&(g>41)
            blue = (b>g*1.4)&(b>68)&(b>r*1.5)
            view = (veg.astype(float)-blue).reshape(-1,3,42).mean(axis=(0,2))
            side = int(view.argmax())-1
            if side and max(view) > .08 and max(view) > view[1]+.095:
                self.stats['green_turn'] += 1
                self.aim_count = 1
                return _turn(4.-pitch, 24.*side)
        return answer


class Field14:
    opening_scale = OPENING_SCALE

    def reset(self):
        super().reset()
        self.field_stats = Counter()
        self.focus = TrunkFocus(self.field_stats)
        self.evacuate = None
        self.last_lift = None
        self.lift_tries = self.lift_fails = self.blocks_used = 0
        self.barriers = 0
        self.unsafe_dig = False
        self.rearm_at = self.roof_wait = 0

    def stage(self, s, allowed):
        if self.sheltering or s['sealed'] or (allowed and 'dig_down' in allowed):
            return 'underground', 1.
        if self.current_goal == 'hunt':
            return 'hunt', .25
        if allowed or s['log'] >= 3 or s['planks'] or s['wooden_pickaxe'] or s['wooden_sword']:
            return 'craft', .5
        return 'opening', self.opening_scale

    def _policy(self, rgb, s, allowed=None):
        stage, strength = self.stage(s, allowed)
        self.field_stats['calls_'+stage] += 1
        atlas = self.model.atlas
        original = atlas.scale
        try:
            atlas.scale = original*strength
            return super()._policy(rgb, s, allowed)
        finally:
            atlas.scale = original

    def _injury_response(self, observation, s):
        t = s['ticks']
        hit = self.prev_state and self.prev_state['life']-s['life'] > .5
        if (hit and self._escape_mode is None and s['air'] >= 299 and t >= self.rearm_at
                and not self.sheltering and not s['sealed'] and s['light'] < 10
                and t-self._escape_last_hit < 150 and t < self._escape_ready):
            self._escape_ready = t
            self.rearm_at = t+100
            self.field_stats['dark_rearm'] += 1
        return super()._injury_response(observation, s)

    def _lift_feedback(self, s):
        if self.last_lift is None:
            return
        y, item, count = self.last_lift
        self.last_lift = None
        consumed = s[item] < count
        self.blocks_used += int(consumed)
        success = consumed and s['y']-y > .78 and abs(s['y']-round(s['y'])) < .1
        self.field_stats['lift_ok' if success else 'lift_failed'] += 1
        self.lift_fails = 0 if success else self.lift_fails + 1

    def _rescue(self, s):
        self._lift_feedback(s)
        if s['y'] >= self.evacuate-.12 and abs(s['y']-round(s['y'])) < .08:
            self.field_stats['height_recovered'] += 1
            self.evacuate = None
            return None
        if abs(s['y']-round(s['y'])) > .08 and self.roof_wait < 3:
            self.roof_wait += 1
            return self._run('settling', 'sneak', [{'sneak':1}]*5)
        self.roof_wait = 0
        material = 'cobblestone' if s['cobblestone'] else 'dirt'
        if s[material] and self.lift_fails < 2 and self.lift_tries < 6:
            self.lift_tries += 1
            self.field_stats['lift_tries'] += 1
            self.last_lift = (s['y'], material, s[material])
            # One place close to the apex. Observe again after landing.
            return self._run('escape_lift','sneak',
                [camera(89.8-s['pitch'],0.), {}, {}] + [{'jump':1}]*(5+self.lift_fails)
                + [{'jump':1,'place':material}] + [{'sneak':1}]*10)
        # A low roof or an exposed side defeats a pillar. Build short screens
        # in different directions without running forward over a cave mouth.
        if self.barriers < 4 and s[material]:
            angle = round(s['yaw']/90)*90 + (0 if self.barriers == 0 else 90)
            self.barriers += 1
            self.field_stats['screens'] += 1
            return self._run('support','sneak',
                [dict(camera(51.-s['pitch'],angular_error(angle,s['yaw'])),sneak=1),
                 {'sneak':1}, {'sneak':1,'place':material}] + [{'sneak':1}]*5)
        self.evacuate = None
        self.field_stats['rescue_exhausted'] += 1
        return None

    def _shaft(self, rgb, s):
        p, m = self.prev_state, self.skill_mem
        if (self.sheltering and p and m.dig_anchor and s['air']>=299
                and s['ticks']-self.last_water_tick>=65 and m.shaft_depth >= 2.):
            fall = p['y']-s['y']
            hit = p['life']-s['life'] > .5
            dropped = fall >= 2.25 and self.last_controller in ('mine','wall','shelter','settling','survey_wall')
            exposed = (self.last_controller == 'survey_wall' and m.shaft_depth >= 6
                       and s['light']<=5 and not self.lamp_settled and open_view(rgb)
                       and self.probe_start is not None and abs(s['y']-self.probe_start)<=2.5)
            if (dropped or hit or exposed) and self.evacuate is None and self.lift_tries < 6:
                self.field_stats['drop_alarm' if dropped else 'hit_alarm' if hit else 'exposure_alarm'] += 1
                self.finished_mining = self.quarry_stopped = self.unsafe_dig = True
                self.escape_to = None
                self.evacuate = min(m.dig_anchor[1]-1, s['y']+min(5.,max(3.,round(fall))))
            if self.evacuate is not None:
                action = self._rescue(s)
                if action:
                    return action
            if self.unsafe_dig and s['sealed']:
                return self._run('rest','sneak',[{'sneak':1}]*32)
        return super()._shaft(rgb,s)

