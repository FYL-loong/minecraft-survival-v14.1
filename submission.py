"""Horizon inference entry. Run from a frozen export."""
from pathlib import Path
from atlas.model import AtlasActor
from atlas.control import Feedback
from horizon.aid import AidControl
from horizon.risk import RiskControl
from horizon.mineral import MineralControl
from horizon.travel import Travel
from prospect.footing import Footing
from prospect.guard import ShaftGuard
from prospect.hazards import Hazards
from recovery import RecoveryAgent
from lamp_controller import FloorLight
from quarry.controller import QuarryControl
from quarry.support import Support
from surface import Surface


from horizon.pickup import FollowUp
from passage.skills import Skills


from shield import ReserveGuard


class HorizonAgent(FollowUp, Hazards, RiskControl, ReserveGuard, AidControl, Feedback, Skills, Footing, Travel, Surface,
                   ShaftGuard, Support, MineralControl, QuarryControl, FloorLight, RecoveryAgent):
    def reset(self):
        super().reset()
        self.model.reset()

    @property
    def temporal_calls(self):
        return self.model.calls

    @property
    def changed_argmax(self):
        return self.model.changed

    @property
    def shift_milli(self):
        return round(self.model.shift*1000)


agent=HorizonAgent(AtlasActor(Path(__file__).resolve().parent/'weights'))
