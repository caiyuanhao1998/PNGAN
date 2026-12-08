"""Train and export the camera-conditioned PNGAN generator from prepared SIDD crops."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

from .prepare_sidd import crop_names, write_manifest


ROOT = Path(__file__).resolve().parents[1]
RIDNET_URL = ('https://raw.githubusercontent.com/GarrickZ2/Image-Denoising/'
              'd9f54574c589e4a6be1dde04ca63242fca813caf/PNGAN/experiment/ridnet.pt')
RIDNET_SHA256 = '8fb7d1731230a1e602e501d2dea519331dd47b0cbd6e55479e890050f756470d'


def frozen_ridnet():
    path = Path(torch.hub.get_dir()) / 'checkpoints' / 'ridnet-8fb7d173.pt'
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != RIDNET_SHA256:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(RIDNET_URL, str(path), hash_prefix=RIDNET_SHA256)
    return path


def run(script, *arguments):
    command = [sys.executable, str(ROOT / script)] + [str(arg) for arg in arguments]
    subprocess.run(command, check=True)


def train(args):
    manifest = args.data / 'training_sources.json'
    if not manifest.is_file():
        raise FileNotFoundError('Missing {}. Run training.prepare_sidd first.'.format(manifest))
    sources = json.loads(manifest.read_text())
    keys = sources['clean_files']
    scenes = {Path(key).parent.name.split('_')[1] for key in keys}
    if len(scenes) < 2:
        raise ValueError('Blind-level fitting needs at least two SIDD scenes. Prepare pairs from two or more scenes.')
    expected = {name for key in keys for name in crop_names(key, sources['crops_per_frame'])}
    data = args.data / 'train'
    for name in ('groundtruth', 'input'):
        if {p.name for p in (data / name).glob('*.png')} != expected:
            raise ValueError('The {} crops differ from the manifest. Run training.prepare_sidd again.'.format(name))

    args.output.mkdir(parents=True, exist_ok=True)
    record = args.output / 'training_sources.json'
    if record.is_file() and json.loads(record.read_text()) != sources:
        raise ValueError('The output directory contains a different training split. Choose a new output directory.')
    if not record.exists():
        write_manifest(record, sources)

    device = torch.device(args.device)
    common = ['--data', data, '--device', args.device, '--workers', args.workers]
    if device.type == 'cuda':
        common.append('--amp')
    quick = args.smoke_test
    smnet, camera, bayer = (args.output / name for name in ('smnet', 'camera', 'bayer'))

    def stage(script, output, *options):
        resume = output / 'training.pt'
        run(script, *common, '--output', output, *options, *(['--resume', resume] if resume.is_file() else []))

    stage('train_noise_generator.py', smnet, '--ridnet-weights', args.ridnet_weights or frozen_ridnet(),
          '--steps', 2 if quick else 4000, '--batch-size', 2 if quick else 8, '--patch-size', 32 if quick else 128,
          '--sigma', 50, '--lr', 2e-4, '--seed', 2021, '--save-every', 500)
    conditioning = ['--manifest', manifest, '--batch-size', 2 if quick else 12, '--patch-size', 32 if quick else 96]
    stage('train_camera_noise.py', camera, *conditioning, '--init', smnet / 'generator.pt',
          '--steps', 4 if quick else 8000, '--stop-after', 2 if quick else 4000, '--lr', 1e-4, '--seed', 3107)
    stage('train_camera_noise.py', bayer, *conditioning, '--init', camera / 'generator.pt',
          '--steps', 2 if quick else 6000, '--lr', 6e-5, '--seed', 4109, '--bayer')
    result = args.output / 'generator.pt'
    run('fit_blind_noise.py', '--data', data, '--manifest', manifest, '--base', bayer / 'generator.pt',
        '--output', result, '--workers', max(1, args.workers))
    print('Inference checkpoint: {}'.format(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Output directory of training.prepare_sidd')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ridnet-weights', type=Path, help='Local original RIDNet ridnet.pt; downloaded if omitted')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke-test', action='store_true', help='Use two updates per neural stage and 32-pixel patches')
    args = parser.parse_args()
    if args.workers < 0:
        parser.error('--workers must be nonnegative')
    train(args)
