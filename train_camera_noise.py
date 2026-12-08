"""Fine-tune PNGAN with signal-dependent noise, camera profiles and residual statistics."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from networks.camera_smnet import CAMERAS, CameraSMNet
from networks.smnet import PixelDiscriminator
from train_noise_generator import PairedPatches, atomic_save, relativistic_loss
from utils.model_utils import checkpoint_state


def camera_key(folder):
    fields = folder.split('_')
    if len(fields) < 4 or fields[2] not in CAMERAS or not fields[3].isdigit():
        raise ValueError('Expected a SIDD capture directory or --manifest for extracted crops: {}'.format(folder))
    return (CAMERAS.index(fields[2]), int(fields[3]))


class CameraPatches(PairedPatches):
    def __init__(self, root, manifest, patch_size, samples, seed):
        super().__init__(root, patch_size, samples, seed)
        by_frame = {}
        if manifest is not None:
            for entry in json.loads(manifest.read_text())['clean_files']:
                frame = Path(entry)
                by_frame[frame.stem] = camera_key(frame.parent.name)
        keys = []
        for clean, _ in self.pairs:
            key = by_frame.get(clean.stem.rsplit('-', 1)[0])
            keys.append(camera_key(clean.parent.name) if key is None else key)
        self.keys = [(-1, 0)] + sorted(set(keys))
        self.profiles = {pair[0]: self.keys.index(key) for pair, key in zip(self.pairs, keys)}

    def __getitem__(self, index):
        clean, noisy, name = self.sample_pair(index)
        return clean, noisy, self.profiles[name]

    def fit_curves(self, bins):
        # Equal per-crop sampling across every training frame. Borrow data from the
        # pooled curve at sparsely observed intensities before fine-tuning.
        shape = (len(self.keys), 3, bins)
        counts, squares = np.zeros(shape), np.zeros(shape)
        frames = Counter()
        for clean, noisy in self.pairs:
            frame = (clean.parent, clean.stem.rsplit('-', 1)[0])
            frames[frame] += 1
            if (frames[frame] - 1) % 4:
                continue
            with Image.open(clean) as gt, Image.open(noisy) as shot:
                step = max(1, int(math.ceil(max(gt.size) / 128.)))
                coords = (max(1, gt.width // step), max(1, gt.height // step))
                a, b = [np.asarray(im.convert('RGB').resize(coords, Image.NEAREST), dtype=np.float32)
                        for im in (gt, shot)]
            indices = np.rint(a * ((bins - 1) / 255.)).astype(np.int32)
            indices += np.arange(3, dtype=np.int32) * bins
            flat = indices.ravel()
            n = np.bincount(flat, minlength=3 * bins).reshape(3, bins)
            ss = np.bincount(flat, weights=np.square((b-a)/255.).ravel(), minlength=3*bins).reshape(3, bins)
            for p in (0, self.profiles[clean]):
                counts[p] += n
                squares[p] += ss
        pooled = (squares[0] + 1e-4) / (counts[0] + 1)
        variance = (squares + 256 * pooled) / (counts + 256)
        return torch.from_numpy(.5 * np.log(np.maximum(variance, (1/255.)**2))).float()


def noise_statistics(noise):
    rms = noise.square().mean(dim=(2, 3), keepdim=True).clamp_min(1e-6).sqrt()
    z = (noise / rms).clamp(-6, 6)
    centered = z - z.mean((2, 3), keepdim=True)
    centered = centered / centered.square().mean((2, 3), keepdim=True).clamp_min(1e-4).sqrt()
    spatial = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0), (0, 4), (4, 0)):
        h, w = centered.shape[-2:]
        left = centered[:, :, :h-dy, max(0, -dx):min(w, w-dx)]
        right = centered[:, :, dy:, max(0, dx):min(w, w+dx)]
        spatial.append((left * right).mean((2, 3)))
    channels = centered.flatten(2)
    colors = torch.bmm(channels, channels.transpose(1, 2)) / channels.shape[-1]
    ordered = z[:, :, ::3, ::3].flatten(2).sort(dim=-1)[0]
    positions = [int(p * (ordered.shape[-1] - 1)) for p in (.02, .1, .25, .5, .75, .9, .98)]
    return z, torch.stack(spatial, -1), colors[:, (0, 0, 1), (1, 2, 2)], ordered[:, :, positions]


def phase_statistics(z):
    h, w = z.shape[-2:]
    h, w = 2*((h-2)//2), 2*((w-2)//2)
    center = z[:,:,1:h+1,1:w+1]
    left, right = z[:,:,1:h+1,:w], z[:,:,1:h+1,2:w+2]
    up, down = z[:,:,:h,1:w+1], z[:,:,2:h+2,1:w+1]
    high = center - .25 * (left + right + up + down)
    features = torch.cat((center.square(), high.square(), center*right, center*down,
                          center[:,(0,0,1)] * center[:,(1,2,2)]),1)
    grouped = features.reshape(z.shape[0], -1, h//2, 2, w//2, 2).mean((2,4))
    return torch.cat((grouped[:,:6].clamp_min(1e-6).sqrt(), grouped[:,6:]),1)


def phase_distance(fake, real):
    # A crop or flip changes the CFA origin. Match all channels with one shared translation.
    scores = [(fake - torch.roll(real,(y,x),(-2,-1))).abs().mean((1,2,3))
              for y in range(2) for x in range(2)]
    return torch.stack(scores).min(0).values


def distribution_loss(fake, real):
    energy = []
    for size in (8, 32):
        curves = [.5 * (F.avg_pool2d(n.square(), size) + (1/255.)**2).log() for n in (fake, real)]
        energy.append(F.smooth_l1_loss(*curves, beta=.25))
    fz, fs, fc, fq = noise_statistics(fake)
    rz, rs, rc, rq = noise_statistics(real)
    loss = .5 * sum(energy) + 1.5 * F.l1_loss(fs, rs) + F.l1_loss(fc, rc) + .35 * F.l1_loss(fq, rq)
    return loss, fz, rz


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device if device.index is not None else 0)
    fmt = torch.channels_last if device.type == 'cuda' else torch.contiguous_format
    dataset = CameraPatches(args.data, args.manifest, args.patch_size, args.steps*args.batch_size, args.seed)
    model = CameraSMNet(torch.tensor(dataset.keys), bayer=args.bayer)
    discriminator = PixelDiscriminator()
    config = dict(steps=args.steps, batch_size=args.batch_size, patch_size=args.patch_size, seed=args.seed,
                  lr=args.lr, amp=args.amp, pairs=len(dataset.pairs), profiles=dataset.keys)
    if args.bayer:
        config['bayer'] = True
    state = torch.load(args.resume, map_location='cpu') if args.resume else None
    if state:
        if state['config'] != config:
            raise ValueError('Incompatible resume settings or camera profiles')
        model.load_state_dict(state['modelG'])
        discriminator.load_state_dict(state['modelD'])
    else:
        initial = checkpoint_state(args.init, 'modelG')
        if 'profile_keys' in initial:
            if not torch.equal(initial['profile_keys'], model.profile_keys):
                raise ValueError('Camera profiles differ from the initialization checkpoint')
            if args.bayer and 'bayer.weight' not in initial:
                initial['bayer.weight'] = model.bayer.weight.detach().clone()
            model.load_state_dict(initial, strict=True)
        else:
            model.backbone.load_state_dict(initial)
            with torch.no_grad():
                model.log_scale.copy_(dataset.fit_curves(model.log_scale.shape[-1]))
    model.to(device=device, memory_format=fmt)
    discriminator.to(device=device, memory_format=fmt)
    heads = [p for n, p in model.named_parameters() if not n.startswith('backbone.')]
    optimizer = torch.optim.Adam([{'params': model.backbone.parameters(), 'lr': args.lr},
                                  {'params': heads, 'lr': 4*args.lr}], betas=(.9, .99))
    adversary = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(.5, .99))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=args.lr*.05)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    start = 0
    if state:
        for name, obj in [('optimizer', optimizer), ('adversary', adversary), ('schedule', schedule), ('scaler', scaler)]:
            obj.load_state_dict(state[name])
        start = state['step']
        del state
    last = args.steps if args.stop_after is None else args.stop_after
    data = DataLoader(dataset, batch_size=args.batch_size, sampler=range(start*args.batch_size, last*args.batch_size),
                      num_workers=args.workers, pin_memory=device.type == 'cuda')
    args.output.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator(device=device)
    print('Training with {} crops and {} camera/ISO profiles'.format(len(dataset.pairs), len(dataset.keys)-1), flush=True)
    for step, (clean, real, profile) in enumerate(data, start+1):
        clean, real = [x.to(device=device, dtype=torch.float32, memory_format=fmt).div_(255) for x in (clean, real)]
        rng.manual_seed(args.seed + step)
        profile = profile.to(device)
        # Auto learns the mixture of training cameras. A specified profile uses its own response.
        profile = profile.masked_fill(torch.rand(profile.shape, device=device, generator=rng) < .3, 0)
        white = torch.randn(clean.shape, device=device, generator=rng)
        optimizer.zero_grad(set_to_none=True)
        discriminator.eval().requires_grad_(False)
        with torch.cuda.amp.autocast(enabled=args.amp):
            fake = model(torch.cat((clean, white), dim=1).contiguous(memory_format=fmt), profile)
        if args.bayer:
            # Evaluate the same sRGB quantization as the real measurement; keep the derivative.
            fake = fake + ((fake * 255.).round() / 255. - fake).detach()
        stats, fake_z, real_z = distribution_loss(fake.float() - clean, real - clean)
        if args.bayer:
            stats = stats + 1.25 * phase_distance(phase_statistics(fake_z), phase_statistics(real_z)).mean()
        with torch.cuda.amp.autocast(enabled=args.amp):
            with torch.no_grad():
                real_score = discriminator(real_z / 3)
            gan = relativistic_loss(real_score, discriminator(fake_z / 3), True)
        loss = stats + (.005 if args.bayer else .012) * gan
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        scaler.step(optimizer)
        adversary.zero_grad(set_to_none=True)
        discriminator.train().requires_grad_(True)
        with torch.cuda.amp.autocast(enabled=args.amp):
            scores = discriminator(torch.cat((real_z, fake_z.detach())) / 3)
            dloss = relativistic_loss(*scores.chunk(2), generator=False)
            if args.bayer:
                dloss = dloss + .012 * scores.float().square().mean()
        scaler.scale(dloss).backward()
        scaler.step(adversary)
        scaler.update()
        schedule.step()
        if step == 1 or step % 100 == 0:
            if not all(math.isfinite(x.item()) for x in (stats, gan, dloss)):
                raise FloatingPointError('Non-finite loss at step {}'.format(step))
            print('step={} statistics={:.4f} G_adv={:.3f} D={:.3f}'.format(step, stats.item(), gan.item(), dloss.item()), flush=True)
        if step % args.save_every == 0 or step == last:
            ckpt = dict(architecture='camera_smnet', modelG=model.state_dict(), step=step, config=config)
            atomic_save(ckpt, args.output/'generator.pt')
            atomic_save(dict(ckpt, modelD=discriminator.state_dict(), optimizer=optimizer.state_dict(),
                             adversary=adversary.state_dict(), schedule=schedule.state_dict(), scaler=scaler.state_dict()),
                        args.output/'training.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, help='SIDD source manifest for folders of extracted crops')
    parser.add_argument('--init', type=Path, help='Setting-1 or camera-conditioned SMNet checkpoint')
    parser.add_argument('--bayer', action='store_true', help='Learn color-filter-array-dependent noise texture')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--stop-after', type=int, help='Stop early while preserving the full learning rate schedule')
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--patch-size', type=int, default=96)
    parser.add_argument('--seed', type=int, default=3107)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--amp', action='store_true')
    args = parser.parse_args()
    if not (args.init or args.resume) or args.patch_size < 32 or min(args.steps, args.batch_size, args.save_every) < 1:
        parser.error('Pass --init or --resume, positive counts and --patch-size >= 32')
    if args.workers < 0 or not math.isfinite(args.lr) or args.lr <= 0 or (args.amp and torch.device(args.device).type != 'cuda'):
        parser.error('Check worker count, learning rate and AMP device')
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        parser.error('--stop-after must be between one and --steps')
    train(args)
