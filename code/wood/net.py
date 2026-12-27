"""Dense trunk detector trained from crosshair labels. No private inputs at runtime."""
from torch import nn


class TrunkNet(nn.Module):
    """Each score sees a 26px square with stride 4 on native 128px RGB."""
    def __init__(self):
        super().__init__()
        layers = []
        cin = 3
        for cout, kernel, stride in [(24, 3, 1), (32, 3, 1), (40, 4, 2),
                                      (48, 3, 1), (64, 4, 2), (80, 3, 1)]:
            layers.extend([nn.Conv2d(cin, cout, kernel, stride, bias=False),
                           nn.BatchNorm2d(cout), nn.SiLU()])
            cin = cout
        self.layers = nn.Sequential(*layers, nn.Conv2d(cin, 1, 1))

    def forward(self, x):
        return self.layers((x - 0.35) * 4)[:, 0]
