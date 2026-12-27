"""Short damage response using only position, vitals and first-person observations."""

from collections import deque
import math

from mc_rl.features import pov_array
from mc_rl.field_agent import camera
from surface import angular_error, water_ahead


def _hit(before, now):
    return before is not None and now['life'] < before['life'] - .5


def _distance(s, point):
    return math.hypot(s['x'] - point[0], s['z'] - point[2])


class Escape:
    """Put before Terrain. Do not restart the time budget when hit repeatedly."""

    def reset(self):
        super().reset()
        self.escape_events = self.escape_moves = self.escape_returns = 0
        self.escape_lifts = self.escape_interrupts = 0
        self._escape_points = deque(maxlen=24)
        self._escape_mode = None
        self._escape_ready = 0
        self._escape_last_hit = -500

    def should_interrupt(self, observation, state):
        damaged = _hit(self.prev_state, state)
        stop = super().should_interrupt(observation, state)
        if damaged:
            # Retain ongoing item use and allow the parent to escape water.
            # Releasing a jump between takeoff and placing the block defeats it.
            stop = stop or self.last_controller not in (
                'meal', 'water', 'support', 'escape_lift', 'light', 'lamp_check', 'roof')
            if stop:
                self.escape_interrupts += 1
        return stop

    def _record_footing(self, s):
        if (self.sheltering or s['life'] < 17 or s['ticks']-self._escape_last_hit < 100
                or s['light'] < 11 or abs(s['y']-round(s['y'])) > .04):
            return
        if self._escape_points and _distance(s, self._escape_points[-1]) < 1.35:
            return
        self._escape_points.append((s['x'], s['y'], s['z'], s['ticks']))

    def _begin_escape(self, s):
        t = s['ticks']
        self._escape_mode = 'run'
        self._escape_start = (s['x'], s['y'], s['z'])
        self._escape_steps = self._escape_blocked = 0
        self._escape_end = t+130
        self._escape_target = next((p for p in reversed(self._escape_points)
                                    if 3 <= _distance(s, p) <= 9 and abs(p[1]-s['y']) <= 2
                                    and 15 <= t-p[3] <= 350), None)
        self._escape_yaw = s['yaw']+160.
        self.escape_events += 1
        if self.pursuit is not None:
            self.pursuit.cooldown = max(self.pursuit.cooldown, t+120)
            self.pursuit.stable = 0

    def _escape_surface(self, observation, s, hit):
        t = s['ticks']
        if t >= self._escape_end or self._escape_steps >= 12:
            self._escape_mode = None
            self._escape_ready = t+32
            return None
        if self._escape_mode == 'rest':
            if hit:
                self._escape_mode = 'run'
                self._escape_yaw += 87.
                self._escape_start = (s['x'], s['y'], s['z'])
            elif s['food'] >= 18 and s['life'] < 17 and t-self._escape_last_hit < 95:
                return self._run('escape_rest', 'sneak', [{'sneak': 1}]*9)
            else:
                self._escape_mode = None
                return None
        target = self._escape_target
        if target and _distance(s, target) < 1.25:
            self.escape_returns += 1
            self._escape_target = target = None
        if (not hit and t-self._escape_last_hit >= 32
                and _distance(s, self._escape_start) >= 5.5
                and (s['sky'] or s['light'] >= 10)):
            self._escape_mode = 'rest'
            return self._run('escape_rest', 'sneak', [{'sneak': 1}]*6)
        if target:
            dx, _, dz, _ = target
            self._escape_yaw = math.degrees(math.atan2(s['x']-dx, dz-s['z']))
        blocked = (self.last_controller == 'escape' and
                   _distance(s, (self.prev_state['x'], 0, self.prev_state['z'])) < .35)
        self._escape_blocked = self._escape_blocked+1 if blocked else 0
        falling = self.prev_state['y']-s['y'] > .45
        bank = water_ahead(pov_array(observation, 128))
        if self._escape_blocked >= 2 or (bank and abs(angular_error(self._escape_yaw, s['yaw'])) < 40):
            self._escape_target = None
            self._escape_yaw += 97.
            self._escape_blocked = 0
        self._escape_steps += 1
        self.escape_moves += 1
        yaw = angular_error(self._escape_yaw, s['yaw'])
        steps = [dict(camera(12.-s['pitch'], yaw), sneak=1)]
        if falling or bank or abs(yaw) > 70:
            # Re-observe after the turn before walking into an unknown drop.
            return self._run('escape', 'sneak', steps + [{'sneak': 1}]*3)
        if self._escape_blocked == 1:
            steps += [{'forward': 1, 'jump': 1}]*6
            name = 'forward_jump'
        else:
            steps += [{'forward': 1, 'sprint': int(s['food'] > 6)}]*6
            name = 'forward'
        return self._run('escape', name, steps + [{'sneak': 1}]*3)

    def _injury_response(self, observation, s):
        hit = _hit(self.prev_state, s)
        t = s['ticks']
        if hit:
            self._escape_last_hit = t
        if (s['air'] < 299 or t-self.last_water_tick < 65 or self.no_land_since is not None
                or self.sheltering or self.skill_mem.shaft_depth >= 2 or s['sealed']):
            self._escape_mode = None
            return None
        if hit and self._escape_mode is None and t >= self._escape_ready:
            self._begin_escape(s)
        if self._escape_mode is None:
            self._record_footing(s)
            return None
        if s['meat'] and s['food'] < 20 and (not self.skill_mem.ate_count or s['food'] <= 14):
            return None
        return self._escape_surface(observation, s, hit)

    def choose(self, observation, s):
        answer = self._injury_response(observation, s)
        if answer is None:
            return super().choose(observation, s)
        # Normal calls do this in FullSkillAgent.choose. Commit once when a
        # rescue replaces that decision, without triggering pursuit or digging.
        self.skill_mem.update_from_transition(self.prev_state, s, self.pending)
        return answer

    def _shaft(self, rgb, s):
        anchor = self.skill_mem.dig_anchor
        if (self.sheltering and anchor and self.skill_mem.shaft_depth >= 3
                and _distance(s, anchor) < 1.5 and s['y'] <= anchor[1]-3
                and _hit(self.prev_state, s) and s['air'] >= 299
                and s['ticks']-self.last_water_tick >= 65 and self.escape_to is None
                and self.placement_attempts < 6 and s['cobblestone']+s['dirt'] > 0):
            # Never run horizontally in a shaft. Let Support manage jumps,
            # placing available blocks and rechecking altitude on each attempt.
            self.escape_lifts += 1
            self.finished_mining = self.quarry_stopped = True
            self.escape_to = min(anchor[1]-1, s['y']+3.)
        return super()._shaft(rgb, s)
