"""PNGAN generator from GarrickZ2/Image-Denoising (see licenses/Image-Denoising.txt)."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def add_input_noise(image, noise_model, sigma, rng=None):
    """Draw the stochastic RGB input to the generator, in [0, 1]."""
    options = dict(device=image.device, dtype=image.dtype, generator=rng)
    if noise_model == 'gaussian':
        noise = torch.randn(image.shape, **options) * sigma / 255.
    elif noise_model == 'shot-read':
        log_shot = torch.empty(1, device=image.device, dtype=image.dtype).uniform_(-4., math.log10(0.012), generator=rng)
        log_read = 2.18 * log_shot + 1.20 + 0.26 * torch.randn(1, **options)
        std = (image * 10 ** log_shot + 10 ** log_read).sqrt()
        noise = torch.randn(image.shape, **options) * std
    else:
        raise ValueError("Unknown synthetic noise model: {}".format(noise_model))
    return (image + noise).clamp(0, 1)


class BlurPool2d(nn.Module):
    """Binomial blur and subsampling adapted from Chris Ha and Ross Wightman."""
    def __init__(self, channels, stride):
        super().__init__()
        coeffs = torch.tensor([0.25, 0.5, 0.25])
        kernel = (coeffs[:, None] * coeffs[None, :]).expand(channels, 1, 3, 3).contiguous()
        self.register_buffer('filt', kernel, persistent=False)
        self.stride = stride
        self.padding = (stride + 1) // 2

    def forward(self, x):
        x = F.pad(x, (self.padding,) * 4, mode='reflect')
        return F.conv2d(x, self.filt, stride=self.stride, groups=x.shape[1])


class FCA(nn.Module):
    def __init__(self, k_size=3):
        super(FCA, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=(k_size, ), padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # feature descriptor on the global spatial information
        y = self.avg_pool(x)
        # Two different branches of ECA module
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        # Multi-scale information fusion
        y = self.sigmoid(y)

        return x * y.expand_as(x) + x


def up_sample(channels, scale=2, k_size=3, padding=1):
    return nn.Sequential(
        nn.Upsample(scale_factor=scale, mode='bilinear', align_corners=False),
        nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=(k_size, k_size), stride=(1, 1), padding=(padding, padding))
    )


class MAB(nn.Module):
    def __init__(self, channels):
        super(MAB, self).__init__()
        self.fca1 = FCA()

        self.down2 = BlurPool2d(channels, stride=2)
        self.fca2 = FCA()
        self.up2 = up_sample(channels, 2)

        self.down3 = BlurPool2d(channels, stride=4)
        self.fca3 = FCA()
        self.up3 = up_sample(channels, 4, k_size=5, padding=0)

        self.conv = nn.Conv2d(in_channels=channels * 3, out_channels=channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))

    def forward(self, x):
        x1 = self.fca1(x)
        x2 = self.up2(self.fca2(self.down2(x)))
        x3 = self.up3(self.fca3(self.down3(x)))
        return self.conv(torch.cat((x1, x2, x3), 1)) + x


class SRG(nn.Module):
    def __init__(self, in_c, out_c):
        super(SRG, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_c, out_channels=out_c, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.mba1 = MAB(out_c)
        self.mba2 = MAB(out_c)
        self.conv2 = nn.Conv2d(in_channels=out_c, out_channels=in_c, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.main = nn.Sequential(
            self.conv1, self.mba1, self.mba2, self.conv2
        )

    def forward(self, x):
        return self.main(x) + x


class Generator(nn.Module):
    def __init__(self, in_c=3, out_c=64):
        super(Generator, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_c, out_channels=out_c, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.srg1 = SRG(out_c, out_c)
        self.srg2 = SRG(out_c, out_c)
        self.srg3 = SRG(out_c, out_c)
        self.conv2 = nn.Conv2d(in_channels=out_c, out_channels=in_c, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        # Upstream modelG checkpoints include both named layers and their main.* aliases.
        self.main = nn.Sequential(
            self.conv1, self.srg1, self.srg2, self.srg3, self.conv2
        )

    def forward(self, x):
        return self.main(x) + x
