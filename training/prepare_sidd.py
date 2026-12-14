"""Prepare the paired SIDD Medium sRGB crops used to train the released generator."""

import argparse
import hashlib
import io
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from PIL import Image


REPO = 'cdtrejo/sidd-medium-lmdb'
REVISION = '7815324edfedc64b3ca8ee59942e389317d05733'
CROP_SIZE = 160
CROPS_PER_FRAME = 24
PREFIX = 'raw/train/'


def fetch(url):
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=(15, 90))
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            status = exc.response.status_code if exc.response is not None else None
            if attempt == 3 or (status is not None and status < 500 and status != 429):
                raise
            time.sleep(2 ** attempt)


def noisy_path(clean):
    return clean.replace('_GT_SRGB_', '_NOISY_SRGB_')


def source_frames(source):
    if source is None:
        listing = fetch('https://huggingface.co/api/datasets/{}/revision/{}'.format(REPO, REVISION)).json()
        files = {item['rfilename'] for item in listing['siblings']}
        frames = sorted(p for p in files if p.startswith(PREFIX) and '_GT_SRGB_' in p)
        if len(frames) != 320 or any(noisy_path(p) not in files for p in frames):
            raise ValueError('Expected 320 complete pairs in the pinned SIDD training split.')
        return {key: None for key in frames}

    # The canonical path also seeds the coordinates, independently of where SIDD was unpacked.
    frames = {}
    for path in sorted(source.rglob('*_GT_SRGB_*')):
        if path.suffix.lower() != '.png':
            continue
        key = PREFIX + path.parent.name + '/' + path.name
        if key in frames:
            raise ValueError('Duplicate SIDD capture: {}'.format(key))
        if not path.with_name(noisy_path(path.name)).is_file():
            raise FileNotFoundError(path.with_name(noisy_path(path.name)))
        frames[key] = path
    if not frames:
        raise ValueError('No SIDD Medium sRGB training pairs found under {}'.format(source))
    return frames


def open_rgb(key, path):
    if path is None:
        url = 'https://huggingface.co/datasets/{}/resolve/{}/{}'.format(REPO, REVISION, key)
        path = io.BytesIO(fetch(url).content)
    with Image.open(path) as image:
        return image.convert('RGB')


def crop_names(key, count=CROPS_PER_FRAME):
    return ['{}-{:02d}.png'.format(Path(key).stem, i) for i in range(count)]


@contextmanager
def atomic_output(destination):
    with NamedTemporaryFile(dir=destination.parent, suffix='.tmp', delete=False) as f:
        temporary = Path(f.name)
    try:
        yield temporary
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_manifest(path, manifest):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


def extract_frame(key, frames, directories, present, crop_size):
    names = crop_names(key)
    if all(name in present for name in names):
        return
    path = frames[key]
    shot = None if path is None else path.with_name(noisy_path(path.name))
    with open_rgb(key, path) as clean, open_rgb(noisy_path(key), shot) as noisy:
        if clean.size != noisy.size or min(clean.size) < crop_size:
            raise ValueError('Unaligned or undersized SIDD pair: {}'.format(key))
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
        rng = random.Random(seed)
        margin = (crop_size - CROP_SIZE) // 2
        for name in names:
            x = rng.randrange(clean.width - CROP_SIZE + 1)
            y = rng.randrange(clean.height - CROP_SIZE + 1)
            if name not in present:
                left = min(max(0, x - margin), clean.width - crop_size)
                top = min(max(0, y - margin), clean.height - crop_size)
                box = (left, top, left + crop_size, top + crop_size)
                for image, folder in zip((clean, noisy), directories):
                    with atomic_output(folder / name) as temporary:
                        image.crop(box).save(temporary, format='PNG', compress_level=1)


def prepare(source, output, workers, crop_size=CROP_SIZE):
    if crop_size < CROP_SIZE or crop_size % 8:
        raise ValueError('Crop size must be a multiple of eight and at least {}'.format(CROP_SIZE))
    frames = source_frames(source)
    keys = sorted(frames)
    if len({Path(key).stem for key in keys}) != len(keys):
        raise ValueError('Expected unique SIDD frame names across captures.')
    random.Random(2021).shuffle(keys)
    manifest = dict(dataset=REPO, revision=REVISION, crop_size=crop_size,
                    crops_per_frame=CROPS_PER_FRAME, clean_files=keys)
    manifest_path = output / 'training_sources.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('This output contains a different set of SIDD frames. Choose a separate directory.')

    directories = [output / 'train' / name for name in ('groundtruth', 'input')]
    expected = {name for key in keys for name in crop_names(key)}
    present = expected
    for folder in directories:
        folder.mkdir(parents=True, exist_ok=True)
        found = {p.name for p in folder.glob('*.png')}
        if found - expected:
            raise ValueError('Unexpected crops in {}. Choose a separate directory.'.format(folder))
        present = present.intersection(found)

    extract = partial(extract_frame, frames=frames, directories=directories, present=present,
                      crop_size=crop_size)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(extract, keys), 1):
            if i % 16 == 0 or i == len(keys):
                print('{}/{} frames, {} paired crops'.format(i, len(keys), i * CROPS_PER_FRAME), flush=True)
    write_manifest(manifest_path, manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, help='Local SIDD Medium sRGB training folder; otherwise download the pinned split')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    prepare(args.source, args.output, args.workers)
