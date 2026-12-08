"""Signal- and camera-conditioned noise generation with a PNGAN SMNet backbone."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from networks.smnet import SMNet


CAMERAS = ('G4', 'GP', 'IP', 'N6', 'S6')


class BayerFilter(nn.Module):
    """A learned 5x5 filter for each RGB channel and each 2x2 Bayer position."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(12, 3, 5, 5))
        color = ((0, 1), (1, 2))
        with torch.no_grad():
            for c in range(3):
                for y in range(2):
                    for x in range(2):
                        kernel = self.weight[4*c + 2*y + x, c]
                        # Bilinear same-color interpolation blended with the learned SMNet texture.
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                if color[(y+dy)%2][(x+dx)%2] == c:
                                    kernel[2+dy,2+dx] = (2-abs(dx))*(2-abs(dy))
                        if color[y][x] == c:
                            kernel.zero_()
                            kernel[2,2] = 1
                        kernel.mul_(.35 / kernel.sum())
                        kernel[2,2] += .65

    def forward(self, image):
        h, w = image.shape[-2:]
        filtered = F.conv2d(F.pad(image, (2,)*4, mode='replicate'), self.weight)
        locations = (2*(torch.arange(h,device=image.device)%2)[:,None] +
                     (torch.arange(w,device=image.device)%2)[None,:])
        indices = locations.view(1,1,1,h,w).expand(image.shape[0],3,1,h,w)
        return filtered.reshape(image.shape[0],3,4,h,w).gather(2,indices).squeeze(2)


class CameraSMNet(nn.Module):
    """Render a clean sRGB image and independent white noise into one camera sample."""

    def __init__(self, profiles, bins=32, bayer=False):
        super().__init__()
        self.backbone = SMNet()
        self.bayer = BayerFilter() if bayer else None
        self.register_buffer('profile_keys', profiles.long().clone())
        count = len(profiles)
        self.log_scale = nn.Parameter(torch.full((count, 3, bins), -3.0))
        self.mixing = nn.Parameter(torch.eye(3).expand(count, 3, 3).clone())
        self.response = nn.Sequential(nn.Conv2d(3, 24, 5, padding=2), nn.LeakyReLU(.2),
                                      nn.Conv2d(24, 6, 3, padding=1))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    @classmethod
    def from_state(cls, state):
        model = cls(state['profile_keys'], state['log_scale'].shape[-1], 'bayer.weight' in state)
        model.load_state_dict(state, strict=True)
        return model

    def profile_names(self):
        return ['auto' if cam < 0 else '{}-{}'.format(CAMERAS[cam], iso)
                for cam, iso in self.profile_keys.tolist()]

    def resolve_profile(self, name):
        names = self.profile_names()
        name = name.lower() if name.lower() == 'auto' else name.upper()
        if name in names:
            return names.index(name)
        camera, _, iso = name.partition('-')
        if camera in CAMERAS and iso.isdigit():
            target = int(iso)
            levels = [(code, i) for i, (cam, code) in enumerate(self.profile_keys.tolist())
                      if cam == CAMERAS.index(camera)]
            for (low, i), (high, j) in zip(levels, levels[1:]):
                if low < target < high:
                    return i, j, math.log(target/low) / math.log(high/low)
        raise ValueError('Unknown camera profile {}. Available: {}'.format(name, ', '.join(names)))

    def forward(self, packed, profile=0, strength=1.0):
        clean, white = packed.split(3, dim=1)
        batch, _, height, width = clean.shape
        if torch.is_tensor(profile) and profile.ndim == 2:
            low, high = profile[:,0].long(), profile[:,1].long()
            weight = profile[:,2].reshape(-1,1,1)
            curve = torch.lerp(self.log_scale[low], self.log_scale[high], weight)
            mix = torch.lerp(self.mixing[low], self.mixing[high], weight)
        elif isinstance(profile, tuple):
            low, high, weight = profile
            curve = torch.lerp(self.log_scale[low], self.log_scale[high], weight).expand(batch, -1, -1)
            mix = torch.lerp(self.mixing[low], self.mixing[high], weight).expand(batch, -1, -1)
        else:
            if isinstance(profile, int):
                profile = self.profile_keys.new_full((batch,), profile)
            curve, mix = self.log_scale[profile], self.mixing[profile]
        # The difference cancels the deterministic image transformation, including edge halos.
        plus, minus = self.backbone(torch.cat((clean + .12 * white, clean - .12 * white))).chunk(2)
        texture = (plus.float() - minus.float()) / .24
        if self.bayer is not None:
            texture = self.bayer(texture).float()
        texture = torch.bmm(mix.float(), texture.flatten(2)).view_as(clean)
        location = (clean.flatten(2).clamp(0, 1) * (curve.shape[-1] - 1))
        lo = location.long()
        hi = (lo + 1).clamp_max(curve.shape[-1] - 1)
        scale = torch.lerp(curve.gather(2, lo), curve.gather(2, hi), location - lo.float())
        scale = scale.view(batch, 3, height, width)
        gain, skew = self.response(clean).float().chunk(2, dim=1)
        scale = (scale + gain.tanh() * 1.5).exp()
        # A signal-dependent asymmetric component permits skew before the sRGB clipping step.
        texture = texture + .25 * skew.tanh() * (texture.square() - 1)
        return (clean + strength * scale * texture).clamp(0, 1)
