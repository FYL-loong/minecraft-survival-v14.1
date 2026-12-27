"""Training only. Demonstrate a 3-log kit followed by a deliberately short mining curriculum."""
import collect_fullskills as collector
from mc_rl.skill_env import FullSkillExpert
class Workshop(FullSkillExpert):
    def survival_strategy(self,s,priv,mem,tracker,hungry):
        both=s['wooden_sword'] and s['wooden_pickaxe']
        if not both:
            if tracker.collected['log'] < 3: return self.chop_toward(s,priv)
            if s['log']: return 'craft_planks'
            if not s['stick'] and s['planks']>=2: return 'craft_stick'
            if not s['crafting_table'] and not tracker.events['table_placed'] and s['planks']>=4: return 'craft_table'
            if s['crafting_table']:
                self.place_tries+=1
                return 'place_table' if self.place_tries%4 else 'back'
            if s['table_near']:
                if not s['wooden_pickaxe'] and s['planks']>=3 and s['stick']>=2: return 'craft_pickaxe'
                if not s['wooden_sword'] and s['planks']>=2 and s['stick']>=1: return 'craft_sword'
            return self.chop_toward(s,priv)
        if s['coal'] and s['stick'] and not s['torch']: return 'craft_torch'
        if s['torch'] and not tracker.events['torch_placed']: return 'place_torch'
        if tracker.events['torch_placed']: return 'sneak'
        if s['hand']!='wooden_pickaxe': return 'equip_pickaxe'
        wall = self._mine_shaft_wall_coal(s,priv)
        if wall: return wall
        if s['y']>34 and self._safe_below_for_quarry(priv): return 'dig_down'
        if not self.shaft_anchor: return self.wander(s,priv)
        return "look_level"
if __name__=="__main__":
    collector.FullSkillExpert=Workshop
    collector.main()
