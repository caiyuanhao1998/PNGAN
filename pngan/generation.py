"""Inference shared by the command line and the PNGAN demo."""

from contextlib import nullcontext
from functools import partial

import torch
import torch.nn.functional as F
from PIL import Image

from .blind_noise import match_noise_level


def forward_padded(model, images, multiple):
    height, width = images.shape[-2:]
    bottom, right = (-height) % multiple, (-width) % multiple
    if bottom or right:
        mode = 'reflect' if bottom < height and right < width else 'replicate'
        images = F.pad(images, (0, right, 0, bottom), mode=mode)
    return model(images)[..., :height, :width]


def predict(model, images, multiple, tile_size=0, tile_context=0):
    height, width = images.shape[-2:]
    if not tile_size or max(height, width) <= tile_size:
        return forward_padded(model, images, multiple).clamp(0, 1)
    output = images.new_empty(images.shape[0], 3, height, width)
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            bottom, right = min(top + tile_size, height), min(left + tile_size, width)
            y = max(0, (top - tile_context) // multiple * multiple) if tile_context else top
            x = max(0, (left - tile_context) // multiple * multiple) if tile_context else left
            crop = images[..., y:bottom + tile_context, x:right + tile_context]
            result = forward_padded(model, crop, multiple)
            output[..., top:bottom, left:right] = result[..., top-y:bottom-y, left-x:right-x]
    return output.clamp_(0, 1)


def exif_profile(source, model):
    """Resolve a supported photo's declared camera and ISO, with a pooled fallback."""
    cameras = {'iphone 7': 'IP', 'pixel': 'GP', 'google pixel': 'GP', 'nexus 6': 'N6',
               'lg g4': 'G4', 'lg-h815': 'G4', 'galaxy s6 edge': 'S6', 'samsung galaxy s6 edge': 'S6'}
    try:
        with (nullcontext(source) if isinstance(source, Image.Image) else Image.open(source)) as photo:
            tags = photo.getexif()
            camera = str(tags.get(272, '')).strip(' \0').lower()
            code = 'S6' if camera.startswith('sm-g925') else cameras.get(camera)
            if code is None:
                return 0
            details = tags.get_ifd(34665) if hasattr(tags, 'get_ifd') and 34665 in tags else {}
            iso = details.get(34855, tags.get(34855))
            if isinstance(iso, (tuple, list)):
                iso = iso[0]
            return model.resolve_profile('{}-{}'.format(code, int(iso)))
    except (OSError, TypeError, ValueError, IndexError, KeyError, SyntaxError, OverflowError):
        return 0


@torch.no_grad()
def generate_batch(model, clean, profiles, device, rng=None, blind=None, strength=1., tile_size=0):
    """Generate one realization per clean CPU tensor, with a resolved profile per image."""
    white = torch.stack([torch.randn(image.shape, generator=rng) for image in clean])
    packed = torch.cat((clean, white), dim=1).to(device)
    if all(profile == profiles[0] for profile in profiles):
        selection = profiles[0]
    else:
        # Each row selects two camera/ISO profiles and their interpolation weight.
        pairs = [(p, p, 0.) if isinstance(p, int) else p for p in profiles]
        selection = torch.tensor(pairs, device=device, dtype=torch.float32)

    missing = [i for i, profile in enumerate(profiles) if profile == 0] if blind else []
    base_strength = strength
    if missing:
        base_strength = torch.full((len(clean), 1, 1, 1), float(strength), device=device)
        base_strength[missing] = 1.
    render = partial(model, profile=selection, strength=base_strength)
    result = predict(render, packed, 4, tile_size, tile_context=32)
    if missing:
        samples = clean[missing]
        desired = blind.batch(samples).to(device) * strength
        result[missing] = match_noise_level(samples.to(device), result[missing], desired)
    return result
