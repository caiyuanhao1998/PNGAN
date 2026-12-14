"""Calibrate PNGAN residuals to train-pair color covariance at several spatial scales."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

from .prepare import DEFAULT_DATA, write_json


def decompose(image):
    a, b = image[::2, ::2], image[::2, 1::2]
    c, d = image[1::2, ::2], image[1::2, 1::2]
    return (
        (a + b + c + d) * .5,
        (a - b + c - d) * .5,
        (a + b - c - d) * .5,
        (a - b - c + d) * .5,
    )


def reconstruct(low, horizontal, vertical, diagonal):
    height, width, channels = low.shape
    result = np.empty((2 * height, 2 * width, channels), dtype=low.dtype)
    result[::2, ::2] = (low + horizontal + vertical + diagonal) * .5
    result[::2, 1::2] = (low - horizontal + vertical - diagonal) * .5
    result[1::2, ::2] = (low + horizontal - vertical - diagonal) * .5
    result[1::2, 1::2] = (low - horizontal - vertical + diagonal) * .5
    return result


def moments(samples):
    n = len(samples)
    return samples.sum(axis=0) / n, samples.T @ samples / n


def matrix_power(matrix, power, limits=(1e-6, np.inf)):
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.clip(values, *limits) ** power) @ vectors.T


def calibrate_band(noise, reference, brightness, reference_brightness, strength, correct_bias):
    flat = noise.reshape(-1, 3)
    target = reference.reshape(-1, 3)
    labels = np.digitize(brightness.reshape(-1), (32, 80, 144, 208))
    target_labels = np.digitize(reference_brightness.reshape(-1), (32, 80, 144, 208))
    mean_src, moment_src = moments(flat)
    mean_dst, moment_dst = moments(target)
    result = np.empty_like(flat)
    for label in np.unique(labels):
        mask = labels == label
        src, dst = flat[mask], target[target_labels == label]
        alpha = len(src) / (len(src) + 128)
        beta = len(dst) / (len(dst) + 128)
        m_src, s_src = moments(src)
        m_dst, s_dst = moments(dst) if len(dst) else (mean_dst, moment_dst)
        m_src = alpha * m_src + (1 - alpha) * mean_src
        m_dst = beta * m_dst + (1 - beta) * mean_dst
        cov_src = alpha * s_src + (1 - alpha) * moment_src - np.outer(m_src, m_src)
        cov_dst = beta * s_dst + (1 - beta) * moment_dst - np.outer(m_dst, m_dst)
        ridge = .04 + .02 * (np.trace(cov_src) + np.trace(cov_dst)) / 6
        regularizer = np.eye(3, dtype=np.float32) * ridge
        root = matrix_power(cov_src + regularizer, .5)
        inverse = matrix_power(cov_src + regularizer, -.5)
        relative = inverse @ (cov_dst + regularizer) @ inverse
        correction = inverse @ matrix_power(relative, strength * .5, (.35**2, 2.8**2)) @ root
        shift = np.clip(m_dst - m_src, -24, 24) * (.5 * strength) if correct_bias else 0
        result[mask] = (src - m_src) @ correction + m_src + shift
    return result.reshape(noise.shape)


def calibrate_image(clean, fake, real, strength, levels, reference_clean=None):
    clean = clean.astype(np.float32)
    reference_clean = clean if reference_clean is None else reference_clean.astype(np.float32)
    brightness = clean.mean(axis=2, keepdims=True)
    reference_brightness = reference_clean.mean(axis=2, keepdims=True)
    synthetic = fake.astype(np.float32) - clean
    target = real.astype(np.float32) - reference_clean
    details = []
    for _ in range(levels):
        brightness = decompose(brightness)[0] * .5
        reference_brightness = decompose(reference_brightness)[0] * .5
        synthetic, *src_details = decompose(synthetic)
        target, *dst_details = decompose(target)
        details.append([
            calibrate_band(src, dst, brightness, reference_brightness, strength, False)
            for src, dst in zip(src_details, dst_details)
        ])
    synthetic = calibrate_band(synthetic, target, brightness, reference_brightness, strength, True)
    for bands in reversed(details):
        synthetic = reconstruct(synthetic, *bands)
    return np.rint(clean + synthetic).clip(0, 255).astype(np.uint8)


def make_bank(args):
    split = args.data / "split.json"
    rows = json.loads(split.read_text())["records"]
    ids = [i for i, row in enumerate(rows) if row["split"] == "train"]
    source = args.data / f"{args.source_bank}.npy"
    source_info = json.loads(source.with_suffix(".json").read_text())
    clean = np.load(args.data / "clean.npy", mmap_mode="r")
    real = np.load(args.data / "real.npy", mmap_mode="r")
    generated = np.load(source, mmap_mode="r")
    split_sha256 = sha256(split.read_bytes()).hexdigest()
    source_clean = clean
    external = "external_clean" in source_info
    if external:
        if args.source_bank != "pngan-div2k" or source_info["split_sha256"] != split_sha256:
            raise ValueError("External bank has an unsupported profile assignment or training split")
        source_clean = np.load(args.data / source_info["external_clean"], mmap_mode="r")
        # Recreate the camera-profile assignment from synthesize.py.
        rng = np.random.default_rng(source_info["seed"])
        profile_ids = rng.integers(len(ids), size=generated.shape[:2])
        profiles = np.array([rows[i]["profile"] for i in ids])
        target_luma = np.array([clean[i, ::4, ::4].mean() for i in ids])
        source_luma = np.array([patch[::4, ::4].mean() for patch in source_clean])
        references = np.empty_like(profile_ids)
        for profile in np.unique(profiles):
            eligible = np.flatnonzero(profiles == profile)
            order = np.argsort(target_luma[eligible])
            eligible = eligible[order]
            draws, positions = np.where(profiles[profile_ids] == profile)
            nearest = np.searchsorted(target_luma[eligible], source_luma[positions])
            nearest += rng.integers(-8, 9, size=len(nearest))
            references[draws, positions] = np.array(ids)[eligible[nearest.clip(0, len(eligible) - 1)]]
    elif source_info["train_indices"] != ids:
        raise ValueError("Input bank and frozen train split disagree")
    source_ids = list(range(len(source_clean))) if external else ids
    if generated.shape[1:] != (len(source_ids), *source_clean.shape[1:]):
        raise ValueError("Input bank and clean crops disagree")
    if any(size % (2 ** args.levels) for size in clean.shape[1:3]):
        raise ValueError("Crop dimensions must be divisible by 2**levels")
    target = args.data / f"{args.bank}.npy"
    metadata = dict(
        source_info, variant=args.bank, source_bank=source.name,
        source_metadata_sha256=sha256(source.with_suffix(".json").read_bytes()).hexdigest(),
        split_sha256=split_sha256, method="luma-binned Haar RGB covariance",
        calibration_strength=args.strength, haar_levels=args.levels, calibration_partition="train",
    )
    if external:
        metadata["reference_sampling"] = "same PNGAN camera and ISO, similar train-crop brightness"
    meta_path = target.with_suffix(".json")
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != metadata or np.load(target, mmap_mode="r").shape != generated.shape:
            raise ValueError("Existing output uses a different configuration")
        print(f"Reusing {target}", flush=True)
        return
    temporary = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(temporary, mode="w+", shape=generated.shape, dtype=np.uint8)

    def run_batch(start):
        stop = min(start + 16, len(source_ids))
        ratios = np.zeros(3, dtype=np.float64)
        for j in range(start, stop):
            clean_patch = source_clean[source_ids[j]]
            for draw in range(len(generated)):
                i = references[draw, j] if external else ids[j]
                reference_clean, real_patch = clean[i], real[i]
                rms = np.mean((real_patch.astype(np.float32) - reference_clean) ** 2)
                fake = generated[draw, j]
                calibrated = calibrate_image(clean_patch, fake, real_patch, args.strength, args.levels, reference_clean)
                output[draw, j] = calibrated
                before = np.mean((fake.astype(np.float32) - clean_patch) ** 2)
                after = np.mean((calibrated.astype(np.float32) - clean_patch) ** 2)
                ratios[0] += 1
                ratios[1] += abs(np.log((.04 + before) / (.04 + rms)))
                ratios[2] += abs(np.log((.04 + after) / (.04 + rms)))
        return ratios

    aggregate = np.zeros(3, dtype=np.float64)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, values in enumerate(pool.map(run_batch, range(0, len(source_ids), 16)), start=1):
            aggregate += values
            if i % 50 == 0:
                print(f"{min(i * 16, len(source_ids))}/{len(source_ids)} calibrated clean crops", flush=True)
    output.flush()
    del output
    temporary.replace(target)
    with target.open("rb") as stream:
        bank_digest = file_digest(stream, "sha256").hexdigest()
    write_json(target.with_suffix(".diagnostics.json"), dict(
        evaluated_on="training pairs used for calibration",
        draws=int(aggregate[0]), bank_sha256=bank_digest,
        mean_abs_log_noise_energy_before=float(aggregate[1] / aggregate[0]),
        mean_abs_log_noise_energy_after=float(aggregate[2] / aggregate[0]),
    ))
    write_json(meta_path, metadata)
    print(f"Wrote {target} with SHA256 {bank_digest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--source-bank", default="pngan-matched")
    parser.add_argument("--bank", default="pngan-calibrated")
    parser.add_argument("--strength", type=float, default=.85)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 0 < args.strength <= 1 or not 1 <= args.levels <= 4 or args.workers < 1:
        parser.error("Check the calibration strength, levels, and workers")
    if args.source_bank == args.bank:
        parser.error("Choose a different name for the calibrated bank")
    make_bank(args)
