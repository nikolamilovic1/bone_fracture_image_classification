import torch.nn as nn

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, in_c, k, s, p, groups=in_c, bias=False),
            nn.BatchNorm2d(in_c), nn.ReLU(inplace=True),
            nn.Conv2d(in_c, out_c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class BaselineCNN(nn.Module):
    def __init__(self, num_classes=1, width=32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, 2, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True)
        )
        self.stage = nn.Sequential(
            DepthwiseSeparableConv(width,   2*width, s=2),
            DepthwiseSeparableConv(2*width, 4*width, s=2),
            DepthwiseSeparableConv(4*width, 4*width),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(4*width, 1 if num_classes==1 else num_classes)
        )
    def forward(self, x):
        x = self.stem(x); x = self.stage(x); x = self.head(x); return x.squeeze(1)
