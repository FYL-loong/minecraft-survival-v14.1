"""Verify that a crafted torch stays in the shaft after the inventory settles."""
from mc_rl.field_agent import camera

class FloorLight:
    def reset(self):
        super().reset()
        self.before_light = None
        self.lit = False

    def _light(self, s):
        # A torch placed against a bare wall can immediately drop as an item.
        # The public light value and persistent consumption are checked together.
        if self.lit:
            return None
        if self.before_light is not None:
            used = s['torch'] < self.before_light
            self.before_light = None
            if used and s['light'] >= 9:
                self.lit = True
                # Look at the torch from above, then at the surrounding wall.
                return self._run('lamp_check','sneak',[camera(65.-s['pitch'],0)]+[{'sneak':1}]*22)
        if not s['torch']:
            return super()._light(s)
        if self.light_tries >= 6:
            return None
        self.before_light = s['torch']
        self.light_tries += 1
        # MineRL place defaults to an upright block. Aim straight at the supporting
        # floor and leave enough time for any unsupported drop to return to inventory.
        return self._run('light','place_torch',
            [camera(89.8-s['pitch'], 73. if self.light_tries>2 else 0)]+
            [{'sneak':1}]*6 + [{'sneak':1,'place':'torch'}]+[{'sneak':1}]*30)
