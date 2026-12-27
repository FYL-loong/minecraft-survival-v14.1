"""v14.1 supplementary safety test, based only on development failures."""
from field14 import Field14


class ReserveGuard(Field14):
    def reset(self):
        super().reset()
        self.stock_pause = False
        self.pressure_exits = 0

    def _injury_response(self, observation, s):
        result = super()._injury_response(observation, s)
        if result is not None or self._escape_mode is not None:
            return result
        t = s['ticks']
        # At the normal retreat deadline, avoid a stationary switch to digging
        # during an ongoing attack. Allow at most two extra retreat windows.
        if (self.pressure_exits < 2 and self.prev_state and 0 < s['life'] <= 15
                and not self.sheltering and not s['sealed'] and not s['sky']
                and s['light'] < 8 and self.skill_mem.shaft_depth < 2
                and self.no_land_since is None and s['air']>=299 and t-self.last_water_tick>=65
                and not (s['meat'] and s['food']<20) and t-self._escape_last_hit<=48
                and sum(t-p[3] <= 140 for p in self._aid_hurt) >= 2):
            self._begin_escape(s)
            self.pressure_exits += 1
            self.field_stats['pressure_retreat'] += 1
            return self._escape_surface(observation,s,False)
        return result

    def _shaft(self, rgb, s):
        p=self.prev_state
        safe = (self.sheltering and s['sealed'] and not s['sky'] and s['air']>=299
                and s['ticks']-self.last_water_tick>=65 and self.skill_mem.shaft_depth>=2
                and abs(s['y']-round(s['y']))<.05 and p and p['y']-s['y']<1.5
                and p['life']-s['life']<=.5 and not self.unsafe_dig
                and self.evacuate is None and self.escape_to is None)
        if safe and self.stock_pause and s['dirt']+s['cobblestone'] < 2:
            return self._run('rest','sneak',[{'sneak':1}]*32)
        self.stock_pause=False
        action = super()._shaft(rgb,s)
        if (safe and self.last_controller=='mine' and action=='dig_down'
                and s['dirt']+s['cobblestone']<2):
            self.field_stats['reserve_stop'] += 1
            self.stock_pause=True
            return self._run('rest','sneak',[{'sneak':1}]*32)
        return action

