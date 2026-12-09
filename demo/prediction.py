from functools import lru_cache
from math import sqrt

import numpy as np
import torch
from PIL import Image, ImageOps

from inference import MODELS
from pngan.blind_noise import BlindNoiseLevel
from pngan.camera_smnet import CameraSMNet
from pngan.generation import exif_profile, generate_batch, predict
from pngan.weights import hub_checkpoint, read_checkpoint


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DENOISERS = {
    "mirnet-sidd": ("PNGAN · MIRNet", "SIDD"),
    "mirnet-polyu": ("PNGAN · MIRNet", "PolyU"),
    "ridnet-nam": ("PNGAN · RIDNet", "Nam"),
}
PROFILES = ["auto", "G4-400", "GP-800", "IP-400", "N6-1600", "S6-100", "S6-800", "S6-3200"]


@lru_cache(maxsize=1)
def load_generator():
    checkpoint = read_checkpoint(hub_checkpoint("camera-smnet"))
    generator = CameraSMNet.from_state(checkpoint["modelG"]).eval().to(DEVICE)
    return generator, BlindNoiseLevel(checkpoint["blind_level"])


@lru_cache(maxsize=len(DENOISERS))
def load_denoiser(key):
    method = key.split("-", 1)[0]
    build, multiple, _, _ = MODELS[method]
    model = build()
    model.load_state_dict(read_checkpoint(hub_checkpoint(key)), strict=True)
    return model.eval().to(DEVICE), multiple


def prepare(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    scale = min(1., 768 / max(width, height), sqrt(512**2 / (width * height)))
    if scale < 1:
        size = max(1, int(width * scale)), max(1, int(height * scale))
        image = image.resize(size, Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255
    return image, torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def to_image(batch):
    pixels = batch[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(pixels)


@torch.inference_mode()
def generate_noise(image, profile, seed):
    generator, estimator = load_generator()
    automatic = profile == "auto"
    selection = exif_profile(image, generator) if automatic else generator.resolve_profile(profile)
    before, clean = prepare(image)
    rng = torch.Generator().manual_seed(seed)
    result = generate_batch(generator, clean, [selection], DEVICE, rng, estimator if automatic else None)
    return before, to_image(result)


@torch.inference_mode()
def denoise(image, key):
    model, multiple = load_denoiser(key)
    before, noisy = prepare(image)
    return before, to_image(predict(model, noisy.to(DEVICE), multiple))
