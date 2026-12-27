"""Short commitments between decisions, retaining Frontier movement on dry ground."""
import math
from mc_rl.agents import TURN_MACROS
from mc_rl.field_agent import camera
from mc_rl.features import pov_array
from surface import water_ahead


class Travel:
    def reset(self):
        super().reset()
        self.shore_exits=self.shore_relapses=self.wood_commits=0
        self._exit_point=None
        self._wet_origin=None
        self._next_push=0
        self._last_turn=None
        self._next_commit=0
        self._lamp_wet_tick=-500
        self._landing_since=None

    def _landing(self,s):
        # The swimmer clears its own timer when it sees two dry steps.
        # Maintain an independent cooldown for placement transactions.
        t=s['ticks']
        dry=s['air']>=299 and abs(round(s['y'])-s['y'])<.035
        if not dry:
            self._landing_since=None
            if s['air']<299 or self.no_land_since is not None:
                self._lamp_wet_tick=t
        elif self._landing_since is None:
            self._landing_since=t
        elif (self.no_land_since is not None and t-self.last_water_tick>=65
              and t-self._landing_since>=8 and s['sealed'] and s['sky']<.5):
            # Surface skips its landing test after entering the shelter.
            self.no_land_since=self.shore_heading=None
            self.dry_steps=0

    def _light(self,s):
        if (s['ticks']-self._lamp_wet_tick<100 and s['torch']
                and self.before_light is None and self.lamp_stock is None
                and not self.lamp_settled and not self.skill_mem.torch_placed):
            self.torch_delays+=1
            return None
        return super()._light(s)

    def _swim(self,s,old):
        if self.no_land_since is None:
            self._wet_origin=(s['x'],s['z'])
            if self._exit_point is not None and s['ticks']-self._exit_point[2]<180:
                self.shore_relapses+=1
                self._exit_point=None
        name=super()._swim(s,old)
        if self.last_controller=='brace' and self.no_land_since is None:
            self.shore_exits+=1
            self._lamp_wet_tick=s['ticks']
            self._exit_point=(s['x'],s['z'],s['ticks'])
        return name

    def _shaft(self,rgb,s):
        if self._exit_point and self._wet_origin and not self.sheltering and not s['sealed']:
            x,z,t=self._exit_point
            if (s['ticks']-t<85 and s['ticks']>=self._next_push and s['life']>=12 and
                    s['air']>=299 and abs(round(s['y'])-s['y'])<.04 and
                    math.hypot(x-s['x'],z-s['z'])<1.4 and s['light']>=7):
                # Make a short, non-jumping move away from the entry point before digging.
                dx,dz=s['x']-self._wet_origin[0],s['z']-self._wet_origin[1]
                if math.hypot(dx,dz)>.9:
                    self._next_push=s['ticks']+70
                    yaw=self._heading(s,(s['x']+dx,s['z']+dz))
                    return self._run('inland','forward',[dict(camera(12-s['pitch'],yaw),sneak=1)]
                                     +[{'forward':1,'sneak':1}]*18+[{'sneak':1}]*4)
        return super()._shaft(rgb,s)

    def choose(self,observation,s):
        self._landing(s)
        name=super().choose(observation,s)
        # Only intercept an ungrounded search proposal. A locked tree, aiming
        # adjustment, safety intervention or crafting action keeps precedence.
        if self.last_controller!='actor' or name not in TURN_MACROS:
            return name
        t=s['ticks']
        direction=1 if 'right' in name else -1
        prev=self._last_turn
        self._last_turn=(direction,t)
        if (prev and prev[0]!=direction and t-prev[1]<=45 and t>=self._next_commit
                and s['life']>=16 and s['stuck']<2 and abs(s['pitch'])<22
                and s['air']>=299 and self.no_land_since is None and s['light']>=9
                and abs(round(s['y'])-s['y'])<.04 and not self.focus.holding
                and not water_ahead(pov_array(observation,128))):
            self.wood_commits+=1
            self._last_turn=None
            self._next_commit=t+45
            return self._run('actor','forward',[{'forward':1,'sneak':1}]*8)
        return name
