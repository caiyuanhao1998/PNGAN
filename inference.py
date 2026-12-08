"""Denoise RGB images or synthesize noise with a PNGAN generator."""

import argparse
import math
import os
from functools import partial
from itertools import groupby
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from skimage import img_as_ubyte
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate
from tqdm import tqdm

import utils
from dataloaders.dataset_rgb import RGBImages
from networks.MIRNet_model import MIRNet
from networks.PNGAN_model import Generator, add_input_noise
from networks.camera_smnet import CameraSMNet
from networks.blind_noise import BlindNoiseLevel, match_noise_level
from networks.smnet import SMNet
from networks.RIDNet.ridnet import RIDNET
from networks.Restormer_model import Restormer


# Constructor, input size multiple, checkpoint key and default weight filename.
MODELS = {
    'mirnet': (MIRNet, 4, 'state_dict', 'MIRNet_polyu.pth'),
    'ridnet': (RIDNET, 1, 'state_dict', 'RIDNet_nam.pth'),
    'restormer': (partial(Restormer, LayerNorm_type='BiasFree'), 8, 'params', 'pngan_finetuned_restormer.pth'),
    'pngan': (Generator, 4, 'modelG', 'pngan_sidd.pt'),
}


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


def load_images(path, method, result_dir):
    targets = path / 'groundtruth'
    if method == 'pngan' and targets.is_dir():
        return RGBImages(targets, result_dir=result_dir)
    if method != 'pngan' and (path / 'input').is_dir():
        return RGBImages(path / 'input', targets if targets.is_dir() else None, result_dir)
    return RGBImages(path, result_dir=result_dir)


def collate_images(samples):
    # Stack consecutive images of the same size while preserving seeded generation order.
    return [default_collate(list(group)) for _, group in
            groupby(samples, key=lambda sample: sample['input'].shape)]


def exif_profile(path, model):
    """Resolve a supported photo's declared camera and ISO, with a pooled fallback."""
    cameras = {'iphone 7': 'IP', 'pixel': 'GP', 'google pixel': 'GP', 'nexus 6': 'N6',
               'lg g4': 'G4', 'lg-h815': 'G4', 'galaxy s6 edge': 'S6', 'samsung galaxy s6 edge': 'S6'}
    try:
        with Image.open(path) as photo:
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
def run(args):
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if args.gpus == 'cpu' else args.gpus
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    build, multiple, state_key, filename = MODELS[args.method]
    weights = args.weights or Path('pre-trained') / filename
    if not weights.is_file():
        raise FileNotFoundError("Checkpoint not found: {}. Pass its local path with --weights.".format(weights))
    dataset = load_images(args.input_dir, args.method, args.result_dir if args.save_images else None)
    loader = DataLoader(dataset, batch_size=args.bs, collate_fn=collate_images)
    payload = torch.load(weights, map_location='cpu')
    state = utils.state_from_checkpoint(payload, state_key, weights)
    camera_model = args.method == 'pngan' and 'profile_keys' in state
    profile_name = getattr(args, 'camera_profile', 'auto')
    strength = getattr(args, 'strength', None)
    blind = None
    if camera_model:
        model = CameraSMNet.from_state(state)
        supplied_profiles = {}
        if profile_name.lower() == 'auto':
            if 'blind_level' in payload:
                blind = BlindNoiseLevel(payload['blind_level'])
            for name, path in zip(dataset.names, dataset.noisy_filenames):
                chosen = exif_profile(path, model)
                if chosen:
                    supplied_profiles[str(name)] = chosen
        profile = model.resolve_profile('auto' if profile_name.lower() == 'pooled' else profile_name)
        if args.noise_model != 'gaussian':
            raise ValueError('Camera-conditioned PNGAN uses Gaussian innovations.')
        if strength is not None and args.sigma is not None:
            raise ValueError('Specify a single strength with --strength or --sigma.')
        if strength is None:
            strength = 1.0 if args.sigma is None else args.sigma / 25.
    else:
        if profile_name != 'auto' or strength is not None:
            raise ValueError('--camera-profile and --strength require a camera-conditioned PNGAN checkpoint.')
        model = SMNet() if args.method == 'pngan' and 'stem.weight' in state else build()
        model.load_state_dict(state, strict=True)
    del payload, state
    model = model.eval().to(device)
    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    print("Using {} on {} with {}".format(args.method, device, weights))
    if camera_model and supplied_profiles:
        print("Matched camera and ISO metadata on {} image(s).".format(len(supplied_profiles)))

    rng = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
    psnr_sum = ssim_sum = 0.
    ssim_count = 0
    for batches in tqdm(loader):
        for batch in batches:
            images = batch['input']
            render = model
            if camera_model:
                white = torch.stack([torch.randn(im.shape, generator=rng) for im in images])
                images = torch.cat((images, white), dim=1)
                selection = profile
                base_strength = strength
                missing = [i for i,name in enumerate(batch['name']) if name not in supplied_profiles] if blind else []
                if missing:
                    base_strength = torch.full((len(images),1,1,1),strength,device=device)
                    base_strength[missing] = 1.
                if supplied_profiles:
                    selections = [supplied_profiles.get(name, profile) for name in batch['name']]
                    packed = [(p,p,0.) if isinstance(p,int) else p for p in selections]
                    selection = torch.tensor(packed, device=device, dtype=torch.float32)
                render = partial(model, profile=selection, strength=base_strength)
            elif args.method == 'pngan':
                sigma = args.sigma if args.sigma is not None else 50.
                images = torch.stack([add_input_noise(im, args.noise_model, sigma, rng) for im in images])
            result = predict(render, images.to(device), multiple, args.tile_size, tile_context=32 if camera_model else 0)
            if blind and missing:
                clean = batch['input'][missing]
                level = blind.batch(clean).to(device) * strength
                result[missing] = match_noise_level(clean.to(device), result[missing], level)
            if 'target' in batch:
                targets = batch['target'].to(device)
                psnr_sum += float(utils.batch_PSNR(result, targets, 1.)) * len(images)
                if min(images.shape[-2:]) >= 11:  # SSIM uses an 11 x 11 window.
                    ssim_sum += utils.batch_SSIM(result, targets) * len(images)
                    ssim_count += len(images)
            if args.save_images:
                for name, image in zip(batch['name'], result.permute(0, 2, 3, 1).cpu().numpy()):
                    output = (args.result_dir / name).with_suffix('.png')
                    output.parent.mkdir(parents=True, exist_ok=True)
                    utils.save_img(output, img_as_ubyte(image))
    if dataset.clean_filenames:
        print("PSNR: {:.2f}".format(psnr_sum / len(dataset)))
        print("SSIM: {:.3f}".format(ssim_sum / ssim_count) if ssim_count else "SSIM: n/a")


def main(default_result_dir='./outputs/'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=MODELS, default='mirnet')
    parser.add_argument('--input_dir', type=Path, default=Path('./datasets/PolyU/'),
                        help='Image, image folder, or dataset with input/ and groundtruth/')
    parser.add_argument('--result_dir', type=Path, default=Path(default_result_dir))
    parser.add_argument('--weights', type=Path, help='Path to the model checkpoint')
    parser.add_argument('--gpus', default=os.environ.get('CUDA_VISIBLE_DEVICES', '0'),
                        help='Comma-separated CUDA device IDs, or cpu')
    parser.add_argument('--bs', type=int, default=1, help='Batch size')
    parser.add_argument('--save_images', dest='save_images', action='store_true', default=True)
    parser.add_argument('--no_save_images', dest='save_images', action='store_false', help='Only compute metrics')
    parser.add_argument('--tile_size', type=int, default=0, help='Process large images in tiles (0 for full images)')
    generation = parser.add_argument_group('PNGAN noise generation')
    generation.add_argument('--noise_model', choices=('gaussian', 'shot-read'), default='gaussian')
    generation.add_argument('--sigma', type=float, help='Gaussian input SD for legacy weights (default 50); for camera-conditioned weights, 25 equals unit strength')
    generation.add_argument('--camera-profile', default='auto', help='Camera-conditioned weights: auto reads EXIF, pooled ignores metadata, S6-800 sets a camera and ISO')
    generation.add_argument('--strength', type=float, help='Multiplier of the camera-conditioned noise (default 1)')
    generation.add_argument('--seed', type=int, help='Seed for reproducible noise')
    args = parser.parse_args()
    if args.bs < 1 or args.tile_size < 0 or any(s is not None and (not math.isfinite(s) or s < 0)
                                               for s in (args.sigma, args.strength)):
        parser.error('--bs must be positive; tile size and noise strengths must be nonnegative and finite')
    run(args)


if __name__ == '__main__':
    main()
