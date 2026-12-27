"""Public observation routing shared by the online learner and the deployed agent."""
from mc_rl.macros import MACRO_INDEX

DUSK = 10400
EMERGENCY_HP = 10

def kit(s):
    return bool(s["wooden_pickaxe"] and s["wooden_sword"])

def shelter_time(s):
    return s['ticks'] >= DUSK or s['life'] <= EMERGENCY_HP or s['food'] <= 4

def goal(s, m):
    if s['meat'] and s['food'] < 20 and (not m.ate_count or s['food'] <= 14):
        return 'eat'
    if (s['coal'] or s['torch']) and not m.torch_placed: return 'torch'
    if shelter_time(s) or m.shaft_depth >= 2:
        return 'torch' if s['wooden_pickaxe'] and not m.torch_placed else 'survive_day'
    if kit(s) or (s['wooden_sword'] and s['ticks'] >= 8500):
        return 'hunt'
    return 'survive_day'

def restrict(mask, s, m):
    # Current inventory is authoritative. Never recraft sticks after spending one on a sword.
    def block(*names):
        for a in names: mask[MACRO_INDEX[a]] = False
    if s['stick']: block('craft_stick')
    if s['crafting_table'] or s['table_near']: block('craft_table')
    for item, macro in [('wooden_pickaxe','craft_pickaxe'),('wooden_sword','craft_sword')]:
        if s[item]: block(macro)
    if not shelter_time(s):
        block('seal_above','dig_down','sneak','noop','use','craft_furnace','place_furnace','smelt_meat')
        if not kit(s) and s['ticks'] < 8500:
            block('attack')
            if s['log'] < 3 and not (s['planks'] or s['stick'] or s['crafting_table'] or s['table_near']):
                block('craft_planks')
        if kit(s) and not s['coal']: block('equip_pickaxe','chop')
    if s['sealed'] and m.shaft_depth>=2 and s['sky']<.5:
        block('forward','back','forward_jump','sprint_jump','attack','seal_above')
    return mask
