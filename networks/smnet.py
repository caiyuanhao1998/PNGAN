"""SMNet and the pixel discriminator for the PNGAN noise-generation experiment."""

import torch
from torch import nn
from torch.nn import functional as F

from networks.PNGAN_model import BlurPool2d, FCA


class MultiScaleAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.full = FCA()
        self.half_path = self.reduced_path(channels, 1)
        self.quarter_path = self.reduced_path(channels, 2)
        self.half_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.quarter_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.fuse = nn.Conv2d(3 * channels, channels, 1)

    @staticmethod
    def reduced_path(channels, levels):
        return nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            *(BlurPool2d(channels, 2) for _ in range(levels)),
            FCA(),
        )

    def forward(self, x):
        size = x.shape[-2:]
        half = F.interpolate(self.half_path(x), size=size, mode='bilinear', align_corners=False)
        quarter = F.interpolate(self.quarter_path(x), size=size, mode='bilinear', align_corners=False)
        return x + self.fuse(torch.cat((self.full(x), self.half_conv(half), self.quarter_conv(quarter)), 1))


class SimpleResidualGroup(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            MultiScaleAttention(channels), MultiScaleAttention(channels),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class SMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, padding=1)
        self.groups = nn.Sequential(*(SimpleResidualGroup(64) for _ in range(3)))
        self.head = nn.Conv2d(64, 3, 3, padding=1)
        # Start on the synthetic input and learn its correction.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, synthetic):
        return synthetic + self.head(self.groups(self.stem(synthetic)))


class PixelDiscriminator(nn.Sequential):
    """Unnormalized logits, one for each RGB pixel (Fig. 2)."""
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 64, 3, padding=1), nn.LeakyReLU(.2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.LeakyReLU(.2),
            nn.Conv2d(128, 256, 3, padding=1), nn.LeakyReLU(.2),
            nn.Conv2d(256, 1, 1),
        )
