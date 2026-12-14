"""Verify and cache the official SIDD+ sRGB validation blocks."""

import argparse
from pathlib import Path, PureWindowsPath

import numpy as np
from scipy.io import loadmat

from .prepare import atomic_output, verify, write_json


FILES = {
    "siddplus_valid_noisy_srgb": "449b17a6b9fa9390e79cf8499ce00e5c6cac3fb2d40d3b3f330fe456db60ca8d",
    "siddplus_valid_gt_srgb": "3f066d52fd8c37d29c79a78aae36708d2ce363f4fed84253d40b2039d9a3cc20",
    "siddplus_valid_metadata": "5a9166b6c3c05281a3a8c49000f71f77fea34caceb86022f0339db7d22743f0b",
}


def prepare_validation(root):
    for name, checksum in FILES.items():
        verify(root / f"{name}.mat", checksum)
    key = "siddplus_valid_metadata"
    metadata = loadmat(root / f"{key}.mat", variable_names=[key], simplify_cells=True)[key]
    capture_ids = [PureWindowsPath(row["Filename"]).parent.parent.name for row in metadata]
    if len(capture_ids) != 32 or len(set(capture_ids)) != 32 or not all(i.isdigit() for i in capture_ids):
        raise ValueError("Expected 32 distinct capture IDs from the SIDD+ metadata")
    for kind, key in (("noisy", "siddplus_valid_noisy_srgb"), ("clean", "siddplus_valid_gt_srgb")):
        images = loadmat(root / f"{key}.mat", variable_names=[key])[key]
        if images.shape != (1024, 256, 256, 3) or images.dtype != np.uint8:
            raise ValueError(f"Unexpected block format in {key}.mat")
        with atomic_output(root / f"{kind}.npy") as temporary, temporary.open("wb") as stream:
            np.save(stream, np.ascontiguousarray(images), allow_pickle=False)
        del images
    write_json(root / "validation.json", dict(
        source="https://bit.ly/siddplus_data",
        mat_hashes=FILES,
        capture_ids=capture_ids,
        blocks_per_capture=32,
    ))
    print(f"Cached 1,024 SIDD+ sRGB pairs from {len(capture_ids)} captures", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing the three official validation MAT files")
    prepare_validation(parser.parse_args().root)
