"""Train PNGAN on aligned sRGB pairs using synthetic setting 1 (AWGN)."""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import vgg16

from networks.PNGAN_model import add_input_noise
from networks.RIDNet.ridnet import RIDNET
from networks.smnet import PixelDiscriminator, SMNet
from utils.model_utils import load_checkpoint


class PairedPatches(Dataset):
    """Sample aligned crops from SIDD Medium or matching groundtruth/ and input/ PNGs."""
    def __init__(self, root, patch_size, samples, seed):
        clean_root = root / 'groundtruth'
        if clean_root.is_dir():
            self.pairs = [(p, root / 'input' / p.relative_to(clean_root))
                          for p in sorted(clean_root.rglob('*')) if p.suffix.lower() == '.png']
        else:
            self.pairs = [(p, p.with_name(p.name.replace('GT_SRGB_', 'NOISY_SRGB_')))
                          for p in sorted(root.rglob('*')) if 'GT_SRGB_' in p.name and p.suffix.lower() == '.png']
        if not self.pairs:
            raise ValueError('No paired training PNGs found in {}'.format(root))
        for _, noisy in self.pairs:
            if not noisy.is_file():
                raise FileNotFoundError(noisy)
        self.patch_size, self.samples, self.seed = patch_size, samples, seed

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        return self.sample_pair(index)[:2]

    def sample_pair(self, index):
        # Seed by sample number so worker scheduling and checkpoint restarts select the same patch.
        rng = random.Random(self.seed * self.samples + index)
        clean_path, noisy_path = self.pairs[rng.randrange(len(self.pairs))]
        size = self.patch_size
        with Image.open(clean_path) as clean, Image.open(noisy_path) as noisy:
            if clean.size != noisy.size or min(clean.size) < size:
                raise ValueError('Invalid or undersized pair: {}'.format(clean_path))
            x = rng.randint(0, clean.width - size)
            y = rng.randint(0, clean.height - size)
            box = (x, y, x + size, y + size)
            arrays = [np.array(im.crop(box).convert('RGB')) for im in (clean, noisy)]
        hflip, vflip = rng.choice((1, -1)), rng.choice((1, -1))
        clean, noisy = [torch.from_numpy(a[::vflip, ::hflip].copy()).permute(2, 0, 1) for a in arrays]
        return clean, noisy, clean_path


def relativistic_loss(real, fake, generator):
    # Eq. 5 takes the batch mean at each pixel before averaging the loss spatially.
    real, fake = real.float(), fake.float()
    real_relative = real - fake.mean(dim=0, keepdim=True)
    fake_relative = fake - real.mean(dim=0, keepdim=True)
    if generator:
        return F.softplus(real_relative).mean() + F.softplus(-fake_relative).mean()
    return F.softplus(-real_relative).mean() + F.softplus(fake_relative).mean()


def atomic_save(value, path):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    use_cuda = device.type == 'cuda'
    if use_cuda:
        torch.cuda.set_device(device if device.index is not None else 0)
        torch.backends.cudnn.allow_tf32 = True
    memory_format = torch.channels_last if use_cuda else torch.contiguous_format

    def place(model):
        return model.to(device=device, memory_format=memory_format)

    g, d = place(SMNet()), place(PixelDiscriminator())
    denoiser = RIDNET(original_rgb_range=True)
    load_checkpoint(denoiser, args.ridnet_weights)
    denoiser = place(denoiser).eval().requires_grad_(False)
    vgg = place(vgg16(pretrained=True).features[:-1]).eval().requires_grad_(False)
    mean = torch.tensor((.485, .456, .406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((.229, .224, .225), device=device).view(1, 3, 1, 1)
    opt_g, opt_d = [torch.optim.Adam(m.parameters(), lr=args.lr, betas=(.9, .9999)) for m in (g, d)]
    sched_g, sched_d = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-6)
                        for opt in (opt_g, opt_d)]
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    dataset = PairedPatches(args.data, args.patch_size, args.steps * args.batch_size, args.seed)
    config = dict(steps=args.steps, batch_size=args.batch_size, patch_size=args.patch_size,
                  seed=args.seed, lr=args.lr, sigma=args.sigma, amp=args.amp, training_pairs=len(dataset.pairs))
    step = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        if state['config'] != config:
            raise ValueError('Use the same training settings and paired dataset to resume.')
        for name, obj in [('modelG', g), ('modelD', d), ('opt_g', opt_g), ('opt_d', opt_d),
                          ('sched_g', sched_g), ('sched_d', sched_d), ('scaler', scaler)]:
            obj.load_state_dict(state[name])
        step = state['step']
        del state
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=range(step * args.batch_size, len(dataset)),
                        num_workers=args.workers, pin_memory=use_cuda)
    args.output.mkdir(parents=True, exist_ok=True)
    noise_rng = torch.Generator(device=device)
    print('Training SMNet ({} parameters) on {} image pairs'.format(
        sum(p.numel() for p in g.parameters()), len(dataset.pairs)), flush=True)
    for step, (clean, real) in enumerate(loader, step + 1):
        clean, real = [x.to(device=device, dtype=torch.float32, memory_format=memory_format,
                            non_blocking=True).div_(255.) for x in (clean, real)]
        synthetic = add_input_noise(clean, 'gaussian', args.sigma, noise_rng.manual_seed(args.seed + step))
        opt_g.zero_grad(set_to_none=True)
        d.eval().requires_grad_(False)
        with torch.cuda.amp.autocast(enabled=args.amp):
            with torch.no_grad():
                rd = denoiser(real)
                real_features = vgg((rd - mean) / std)
                real_score = d(real)
            fake = g(synthetic).clamp(0, 1)
            fd = denoiser(fake)
            image_loss = F.l1_loss(fd, rd)
            perceptual = F.mse_loss(vgg((fd - mean) / std), real_features)
            adversarial = relativistic_loss(real_score, d(fake), generator=True)
            g_loss = image_loss + .006 * perceptual + .0008 * adversarial
        scaler.scale(g_loss).backward()
        scaler.step(opt_g)

        opt_d.zero_grad(set_to_none=True)
        d.train().requires_grad_(True)
        with torch.cuda.amp.autocast(enabled=args.amp):
            real_score, fake_score = d(torch.cat((real, fake.detach()))).chunk(2)
            d_loss = relativistic_loss(real_score, fake_score, generator=False)
        scaler.scale(d_loss).backward()
        scaler.step(opt_d)
        scaler.update()
        sched_g.step()
        sched_d.step()
        if step == 1 or step % args.log_every == 0:
            values = [x.item() for x in (image_loss, perceptual, adversarial, d_loss)]
            if not all(math.isfinite(x) for x in values):
                raise FloatingPointError('Nonfinite loss at step {}'.format(step))
            print('step={} L1={:.5f} VGG={:.5f} G_adv={:.4f} D={:.4f}'.format(step, *values), flush=True)
        if step == args.steps or step % args.save_every == 0:
            weights = dict(architecture='smnet', modelG=g.state_dict(), step=step, config=config)
            atomic_save(weights, args.output / 'generator.pt')
            atomic_save(dict(weights, modelD=d.state_dict(), opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(),
                             sched_g=sched_g.state_dict(), sched_d=sched_d.state_dict(), scaler=scaler.state_dict()),
                        args.output / 'training.pt')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--ridnet-weights', type=Path, required=True, help='Original RIDNet real-image checkpoint, ridnet.pt (RGB range 255)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', type=Path)
    p.add_argument('--steps', type=int, default=700000)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--patch-size', type=int, default=128)
    p.add_argument('--sigma', type=float, default=50.)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=2021)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--amp', action='store_true', help='Use CUDA mixed precision')
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--save-every', type=int, default=1000)
    args = p.parse_args()
    if (min(args.steps, args.batch_size, args.log_every, args.save_every) < 1 or args.patch_size < 16
            or args.workers < 0 or not math.isfinite(args.sigma) or args.sigma < 0
            or not math.isfinite(args.lr) or args.lr < 1e-6 or (args.amp and torch.device(args.device).type != 'cuda')):
        p.error('Check batch, patch, step counts, sigma, learning rate and the device for AMP.')
    train(args)
