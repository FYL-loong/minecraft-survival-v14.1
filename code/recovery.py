"""Separate transfer study. Same frozen DAPG weights with a foreground verifier and recovery."""
from mc_rl.field_agent import FullSkillAgent, camera
from mc_rl.expedition import DUSK
from wildlife2.pursuit import Pursuit

class RecoveryAgent(FullSkillAgent):
    def reset(self):
        super().reset()
        self.pursuit=Pursuit()
        self.recover_deadline=None
        self.sprint_count=0

    def _shaft(self, rgb, s):
        # With full food, a single large fall need not immediately end the surface phase.
        if not self.sheltering and s["ticks"]<DUSK and s['food']>=18 and s['life']>=5:
            if self.recover_deadline is None: self.recover_deadline=s['ticks']+110
            if s['ticks'] < self.recover_deadline:
                return self._run("recover","sneak",[{"sneak":1}]*12)
        if s['life']>=14 and self.skill_mem.shaft_depth<8 and self.swings<8 and self.stalled<3:
            self.finished_mining=False
        if s['sealed'] and 0<s['life']<13 and s['food']>=18 and s['ticks']<15000:
            return self._run("recover","sneak",[{"sneak":1}]*15)
        # At a stable roof, retain the actor's conditional side-work decision.
        # Probe at a lower elevation to collect drops beside the player.
        name=super()._shaft(rgb,s)
        if self.last_controller=='wall' and self.custom:
            self.custom[0]['camera'][0]+=38.
        return name

    def choose(self, observation, s):
        previous=self.prev_state
        falling=previous is not None and previous['y']-s['y']>1.5
        name=super().choose(observation,s)
        if s['life']>15: self.recover_deadline=None
        if self.last_controller in ('survey','track','travel') and falling:
            return self._run('brace','sneak',[{'sneak':1}]*8)
        if self.last_controller=='travel' and name=='sprint_jump':
            self.sprint_count+=1
            # Change direction in a short loop instead of sprinting straight across unseen terrain.
            if self.sprint_count%3==0:
                return self._run('travel','sprint_jump',[camera(-s['pitch'],106),{}]+[{'forward':1,'sprint':1,'jump':1}]*16)
        return name
