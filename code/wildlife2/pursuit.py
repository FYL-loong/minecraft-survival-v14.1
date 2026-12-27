"""Use the same pursuit logic with the hard-negative checkpoint."""
from functools import lru_cache
from pathlib import Path
import torch
from hunt.pursuit import Pursuit as Locator
from wildlife.pursuit import Pursuit as Base
from wildlife.verifier import Verifier

@lru_cache(maxsize=1)
def load_verifier():
    payload=torch.load(Path(__file__).with_name('verify.pt'),map_location='cpu',weights_only=True)
    net=Verifier().eval()
    net.load_state_dict(payload['model'])
    return net

class Pursuit(Base):
    def __init__(self):
        # Keep the same state and gates, avoiding a second verifier checkpoint.
        Locator.__init__(self)
        self.verifier=load_verifier()
        self.gate=.75
        self.swing_gate=.80
        self.wolf_limit=.015
        self.stable=self.recent_hits=0
        self.blocked_wolves=self.rejected=0
        self.last_scores=(0.,0.)
        self.last_risk=-1000
        self.recent_veto=-1000
        self.uncertain_steps=0
