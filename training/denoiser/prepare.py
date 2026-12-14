"""Prepare the frozen SIDD training split, PNGAN banks and validation blocks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile, copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import zlib

import numpy as np
from PIL import Image
import requests

from training import prepare_sidd
from training.prepare_sidd import atomic_output, write_manifest as write_json


DEFAULT_DATA = Path("data/denoiser")
DATASET = "CaiYuanhao/PNGAN-Noise-Pairs"
DATASET_REVISION = "d5bfe39bc46a77ba507304e7df197343467367a6"
CONFIGS = ("sidd_160", "sidd_288", "div2k_residual")
SIDD_BANKS = ("pngan-matched", "pngan-calibrated")
DIV2K_BANKS = ("pngan-div2k", "pngan-div2k-calibrated")
BASELINE = "restormer-baseline.pth"
BASELINE_URL = "https://github.com/swz30/Restormer/releases/download/v1.0/real_denoising.pth"
BASELINE_SHA256 = "4cae18bed8a291b9a5deeeab48756bbe6f61fcf7f31a4cca0969b24608601387"
VALIDATION_FILES = {
    "input_crops.lmdb/data.mdb": "e7d2c94757629f6b9d9cebecb4795a6d87fcc6e25de88e18c14aaa057ad41105",
    "gt_crops.lmdb/data.mdb": "0f0246417379beb52ac1ce6779ccb3f669440749e69ff82bc3f50223092340f6",
}


def read_rgb(source):
    with Image.open(source) as image:
        return np.asarray(image.convert("RGB"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(path, sha256):
    if digest(path) != sha256:
        raise ValueError(f"SHA-256 mismatch for {path}")


def matches(path, spec):
    return path.is_file() and path.stat().st_size == spec["size"] and digest(path) == spec["sha256"]


@contextmanager
def stage_arrays(output, specs, shapes):
    """Replace a cache only after every staged array passes the release checksum."""
    with TemporaryDirectory(prefix=".arrays-", dir=output) as folder:
        root = Path(folder)
        arrays = [np.lib.format.open_memmap(root / spec["name"], mode="w+", dtype=np.uint8, shape=shape)
                  for spec, shape in zip(specs, shapes, strict=True)]
        yield arrays
        for array in arrays:
            array.flush()
        for spec in specs:
            verify(root / spec["name"], spec["sha256"])
        for spec in specs:
            name = spec["name"]
            (root / name).replace(output / name)


def ensure_pairs(output, source_metadata, args, specs, side):
    if all(matches(output / spec["name"], spec) for spec in specs):
        return
    split = json.loads((source_metadata / "split.json").read_text())
    published_sources = json.loads((source_metadata / "training_sources.json").read_text())
    verify(source_metadata / "training_sources.json", split["source_manifest_sha256"])
    paired_crops = args.paired_crops
    if paired_crops is None:
        paired_crops = output / "source-crops"
        prepare_sidd.prepare(args.sidd_source, paired_crops, args.workers, crop_size=side)
    manifest = json.loads((paired_crops / "training_sources.json").read_text())
    if manifest != dict(published_sources, crop_size=side):
        raise ValueError(f"{paired_crops} does not contain the pinned SIDD source crops at {side} pixels")
    records = split["records"]
    shape = (len(records), side, side, 3)
    with stage_arrays(output, specs, (shape, shape)) as (clean, real):
        groundtruth = paired_crops / "train" / "groundtruth"
        noisy = paired_crops / "train" / "input"

        def cache_pair(item):
            index, record = item
            name = record["name"]
            clean[index] = read_rgb(groundtruth / name)
            real[index] = read_rgb(noisy / name)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for index, _ in enumerate(pool.map(cache_pair, enumerate(records)), 1):
                if index % 960 == 0:
                    print(f"Cached {index}/{len(records)} SIDD pairs", flush=True)


def bank_rows(bundle, release, columns):
    from pyarrow.parquet import ParquetFile

    seen = 0
    for spec in release["shards"]:
        path = bundle / spec["path"]
        if not matches(path, spec):
            raise ValueError(f"Dataset shard checksum mismatch for {path}")
        shard = ParquetFile(path)
        if shard.metadata.num_rows != spec["rows"]:
            raise ValueError(f"Unexpected row count in {path}")
        for batch in shard.iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                index, draw = divmod(seen, release["draws"])
                if row["bank_index"] != index or row["draw"] != draw:
                    raise ValueError(f"Unexpected bank index or draw in {path}")
                yield row
                seen += 1
    if seen != release["rows"]:
        raise ValueError(f"Expected {release['rows']} noise draws, got {seen}")


def build_sidd_bank(output, bundle, release, specs):
    side = release["crop_size"]
    shape = (release["draws"], release["clean_crops"], side, side, 3)
    columns = ("bank_index", "draw", "pngan", "calibrated")
    with stage_arrays(output, specs, (shape, shape)) as (raw, calibrated):
        for row in bank_rows(bundle, release, columns):
            where = (row["draw"], row["bank_index"])
            raw[where] = read_rgb(BytesIO(row["pngan"]["bytes"]))
            calibrated[where] = read_rgb(BytesIO(row["calibrated"]["bytes"]))


def build_div2k_bank(output, bundle, release, specs, archive_path, manifest):
    verify(archive_path, manifest["source_sha256"])
    side = release["crop_size"]
    shape = (release["clean_crops"], side, side, 3)
    bank_shape = (release["draws"], *shape)
    columns = ("bank_index", "draw", "source", "x", "y", "pngan_delta", "calibrated_delta")
    with stage_arrays(output, specs, (shape, bank_shape, bank_shape)) as (clean, raw, calibrated), \
            ZipFile(archive_path) as archive:
        image = None
        current = None
        for row in bank_rows(bundle, release, columns):
            source, index, draw = row["source"], row["bank_index"], row["draw"]
            if current != source:
                with archive.open(source) as stream, Image.open(stream) as full:
                    image = full.convert("RGB")
                current = source
            if draw == 0:
                x, y = row["x"], row["y"]
                clean[index] = np.asarray(image.crop((x, y, x + side, y + side)))
            pixels = clean[index].astype(np.int16)
            for array, column in ((raw, "pngan_delta"), (calibrated, "calibrated_delta")):
                delta = np.frombuffer(zlib.decompress(row[column]), dtype="<i2").reshape(pixels.shape)
                array[draw, index] = pixels + delta


def install_file(destination, sha256, source):
    if destination.is_file() and digest(destination) == sha256:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(destination) as temporary:
        copyfile(source(), temporary)
        verify(temporary, sha256)


def ensure_reference_files(args):
    from huggingface_hub import hf_hub_download

    baseline = args.output / BASELINE
    if args.baseline:
        install_file(baseline, BASELINE_SHA256, lambda: args.baseline)
    elif not baseline.is_file() or digest(baseline) != BASELINE_SHA256:
        with atomic_output(baseline) as temporary, requests.get(BASELINE_URL, stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            with temporary.open("wb") as stream:
                copyfileobj(response.raw, stream)
            verify(temporary, BASELINE_SHA256)

    def validation_path(relative):
        if args.validation_source:
            return args.validation_source / relative
        return hf_hub_download(repo_id=prepare_sidd.REPO, repo_type="dataset", filename=f"val/{relative}",
                               revision=prepare_sidd.REVISION, cache_dir=args.output / ".hub")

    for relative, checksum in VALIDATION_FILES.items():
        install_file(args.output / "val" / relative, checksum, lambda: validation_path(relative))


def resolve_bundle(args, sidd_config):
    if args.bundle:
        return args.bundle
    from huggingface_hub import snapshot_download

    paths = ["metadata/release.json", f"metadata/{sidd_config}/*.json",
             f"metadata/{args.config}/*.json", f"data/{args.config}/*.parquet"]
    return Path(snapshot_download(repo_id=DATASET, repo_type="dataset", revision=DATASET_REVISION,
                                  allow_patterns=paths, max_workers=args.workers, cache_dir=args.output / ".hub"))


def prepare(args):
    sidd_config = "sidd_288" if args.config == "sidd_288" else "sidd_160"
    bundle = resolve_bundle(args, sidd_config)
    metadata = bundle / "metadata"
    configs = json.loads((metadata / "release.json").read_text())["configs"]
    release = configs[args.config]
    sidd_release = configs[sidd_config]
    split = metadata / sidd_config / "split.json"
    verify(split, sidd_release["source_split_sha256"])
    destination = args.output / "split.json"
    if destination.exists() and destination.read_bytes() != split.read_bytes():
        raise ValueError(f"{args.output} contains a different SIDD split. Use a separate output directory.")

    paired_specs = [spec for spec in sidd_release["cache_files"] if spec["name"] in ("clean.npy", "real.npy")]
    ensure_pairs(args.output, metadata / sidd_config, args, paired_specs, sidd_release["crop_size"])

    names = DIV2K_BANKS if args.config == "div2k_residual" else SIDD_BANKS
    specs = [spec for spec in release["cache_files"] if spec["name"] not in ("clean.npy", "real.npy")]
    if not all(matches(args.output / spec["name"], spec) for spec in specs):
        print(f"Reconstructing {release['rows']} PNGAN draws from {args.config}", flush=True)
        if args.config == "div2k_residual":
            manifest = json.loads((metadata / args.config / "div2k-clean.json").read_text())
            build_div2k_bank(args.output, bundle, release, specs, args.div2k_archive, manifest)
        else:
            build_sidd_bank(args.output, bundle, release, specs)

    ensure_reference_files(args)
    manifests = [metadata / args.config / f"{name}.json" for name in names]
    if args.config == "div2k_residual":
        manifests.append(metadata / args.config / "div2k-clean.json")
    for path in (*manifests, split):
        with atomic_output(args.output / path.name) as temporary:
            copyfile(path, temporary)
    print(f"Prepared and verified {args.config} in {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--config", choices=CONFIGS, default="sidd_160")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bundle", type=Path, help="Reuse a local checkout or snapshot of the dataset")
    crop_source = parser.add_mutually_exclusive_group()
    crop_source.add_argument("--sidd-source", type=Path, help="Directory containing original SIDD Medium sRGB frames")
    crop_source.add_argument("--paired-crops", type=Path, help="Reuse crops and manifest from training.prepare_sidd")
    parser.add_argument("--validation-source", type=Path, help="Reuse the pinned SIDD validation LMDBs")
    parser.add_argument("--baseline", type=Path, help="Reuse the official Restormer initialization")
    parser.add_argument("--div2k-archive", type=Path, help="Original DIV2K_train_HR.zip for the residual configuration")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.config == "div2k_residual" and args.div2k_archive is None:
        parser.error("--config div2k_residual requires --div2k-archive")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(args)
