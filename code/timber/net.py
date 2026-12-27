"""Predict background, far trunk and reachable trunk from a 42x42 native crop."""
from torch import nn

class ReachNet(nn.Module):
    def __init__(self):
        super().__init__()
        stack = []
        cin = 3
        for cout, kernel, stride in [(24,3,1), (32,3,1), (48,4,2), (64,3,1),
                                     (80,4,2), (96,3,1), (128,3,1), (128,3,1)]:
            stack.extend((nn.Conv2d(cin, cout, kernel, stride, bias=False),
                          nn.BatchNorm2d(cout), nn.SiLU()))
            cin = cout
        self.body = nn.Sequential(*stack, nn.Conv2d(cin, 3, 1))

    def forward(self, x):
        return self.body((x-.35)*4)
