"""
[file]          sdan.py
[description]   SDAN model and its building blocks.
"""

import math

import torch
import torch.nn as nn


class MultiScaleFeatureExtraction(nn.Module):
    def __init__(self, in_ch, branch=32):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(in_ch, branch, 3, padding=1),
                                nn.BatchNorm2d(branch), nn.ReLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(in_ch, branch, 5, padding=2),
                                nn.BatchNorm2d(branch), nn.ReLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(in_ch, branch, 7, padding=3),
                                nn.BatchNorm2d(branch), nn.ReLU(inplace=True))
        self.b4 = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1),
                                nn.Conv2d(in_ch, branch, 1),
                                nn.BatchNorm2d(branch), nn.ReLU(inplace=True))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)


class TimeFreqDecoupled(nn.Module):
    def __init__(self, ch=128, branch=64, kt=7, kf=7):
        super().__init__()
        self.t = nn.Sequential(nn.Conv2d(ch, branch, (1, kt), padding=(0, kt//2)),
                               nn.BatchNorm2d(branch), nn.ReLU(inplace=True))
        self.f = nn.Sequential(nn.Conv2d(ch, branch, (kf, 1), padding=(kf//2, 0)),
                               nn.BatchNorm2d(branch), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(nn.Conv2d(branch*2, ch, 1),
                                  nn.BatchNorm2d(ch), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.fuse(torch.cat([self.t(x), self.f(x)], dim=1))


class DynChannelAttn(nn.Module):
    def __init__(self, ch, gamma=2, b=1):
        super().__init__()
        t = int(abs(math.log2(ch)/gamma + b/gamma))
        k = t if t % 2 == 1 else t + 1
        k = max(k, 3)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, k, padding=k//2, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        z = self.gap(x).squeeze(-1).squeeze(-1).unsqueeze(1)
        a = self.sig(self.conv(z)).squeeze(1).unsqueeze(-1).unsqueeze(-1)
        return x * a


class SDAN(nn.Module):
    def __init__(self, in_channels=18, n_classes=9, mid=128):
        super().__init__()
        self.msfe = MultiScaleFeatureExtraction(in_channels, mid//4)
        self.tfdm = TimeFreqDecoupled(mid, mid//2)
        self.dcam = DynChannelAttn(mid)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(mid, mid//2), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(mid//2, n_classes))

    def forward(self, x):
        x = self.msfe(x)
        x = self.tfdm(x)
        x = self.dcam(x)
        return self.head(self.pool(x).flatten(1))
