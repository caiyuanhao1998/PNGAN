"""Denoise RGB images or synthesize noise with a PNGAN generator."""

import argparse
import math
import os
from functools import partial
from itertools import groupby
from pathlib import Path

import torch
import torch.nn.functional as F
from skimage import img_as_ubyte
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate
from tqdm import tqdm

import utils
from dataloaders.dataset_rgb import RGBImages
from networks.MIRNet_model import MIRNet
from networks.PNGAN_model import Generator
from networks.RIDNet.ridnet import RIDNET
from networks.Restormer_model import Restormer


# Constructor, input size multiple, checkpoint key and default weight filename.
MODELS = {
    'mirnet': (MIRNet, 4, 'state_dict', 'MIRNet_polyu.pth'),
    'ridnet': (RIDNET, 1, 'state_dict', 'RIDNet_nam.pth'),
    'restormer': (partial(Restormer, LayerNorm_type='BiasFree'), 8, 'params', 'pngan_finetuned_restormer.pth'),
    'pngan': (Generator, 4, 'modelG', 'pngan_sidd.pt'),
}


def add_input_noise(image, noise_model, sigma, rng):
    """Sample the generator's synthetic input on an RGB image in [0, 1]."""
    if noise_model == 'gaussian':
        noise = torch.randn(image.shape, generator=rng) * sigma / 255.
    else:
        # SIDD shot/read noise parameters from the Image-Denoising implementation.
        log_shot = torch.empty(1).uniform_(-4., math.log10(0.012), generator=rng)
        log_read = 2.18 * log_shot + 1.20 + 0.26 * torch.randn(1, generator=rng)
        std = (image * 10 ** log_shot + 10 ** log_read).sqrt()
        noise = torch.randn(image.shape, generator=rng) * std
    return (image + noise).clamp(0, 1)


def forward_padded(model, images, multiple):
    height, width = images.shape[-2:]
    bottom, right = (-height) % multiple, (-width) % multiple
    if bottom or right:
        mode = 'reflect' if bottom < height and right < width else 'replicate'
        images = F.pad(images, (0, right, 0, bottom), mode=mode)
    return model(images)[..., :height, :width]


def predict(model, images, multiple, tile_size=0):
    height, width = images.shape[-2:]
    if not tile_size or max(height, width) <= tile_size:
        return forward_padded(model, images, multiple).clamp(0, 1)
    output = torch.empty_like(images)
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            rows = slice(top, top + tile_size)
            cols = slice(left, left + tile_size)
            output[..., rows, cols] = forward_padded(model, images[..., rows, cols], multiple)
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
    model = build()
    utils.load_checkpoint(model, weights, state_key)
    model = model.eval().to(device)
    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    print("Using {} on {} with {}".format(args.method, device, weights))

    rng = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
    psnr_sum = ssim_sum = 0.
    ssim_count = 0
    for batches in tqdm(loader):
        for batch in batches:
            images = batch['input']
            if args.method == 'pngan':
                images = torch.stack([add_input_noise(im, args.noise_model, args.sigma, rng) for im in images])
            result = predict(model, images.to(device), multiple, args.tile_size)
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
    generation.add_argument('--sigma', type=float, default=50., help='Gaussian input noise standard deviation in 8-bit units')
    generation.add_argument('--seed', type=int, help='Seed for reproducible noise')
    args = parser.parse_args()
    if args.bs < 1 or args.tile_size < 0 or not math.isfinite(args.sigma) or args.sigma < 0:
        parser.error('--bs must be positive, --tile_size and --sigma must be nonnegative and finite')
    run(args)


if __name__ == '__main__':
    main()
