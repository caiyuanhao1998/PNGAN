"""Score frozen denoisers on real sRGB validation pairs."""

import argparse
import csv
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path
import time

import lmdb
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.functional import conv2d, pad

from pngan.weights import read_checkpoint
from .prepare import DEFAULT_DATA, write_json
from .train import begin_ddp, image_tensor, model_for, state_dict


def decode(tx, indices):
    images = []
    for i in indices:
        data = tx.get(f"ValidationBlocksSrgb_{i}".encode())
        if data is None:
            raise KeyError(f"Official SIDD block {i} is missing")
        with Image.open(io.BytesIO(data)) as image:
            images.append(np.asarray(image.convert("RGB")))
    return np.stack(images)


def gaussian_window(device):
    coords = torch.arange(-5, 6, device=device, dtype=torch.float32)
    window = (-coords.square() / (2 * 1.5**2)).exp()
    window /= window.sum()
    return torch.outer(window, window).expand(3, 1, 11, 11).contiguous()


def ssim(prediction, truth, window):
    def mean(image):
        return conv2d(image, window, groups=3)
    return similarity(prediction, truth, mean)


def volume_ssim(prediction, truth, window, colors):
    """Use the last RGB dimension as the third spatial axis of the Gaussian."""
    radius = window.shape[-1] // 2

    def mean(image):
        spatial = conv2d(pad(image, (radius,) * 4, mode="replicate"), window, groups=3)
        return torch.einsum("ij,bjhw->bihw", colors, spatial)

    return similarity(prediction, truth, mean)


def similarity(prediction, truth, mean):
    m1, m2 = mean(prediction), mean(truth)
    m1_sq, m2_sq, cross = m1.square(), m2.square(), m1 * m2
    d1 = (mean(prediction.square()) - m1_sq).clamp_min_(0)
    d2 = (mean(truth.square()) - m2_sq).clamp_min_(0)
    d_cross = mean(prediction * truth) - cross
    score = ((2 * cross + .01**2) * (2 * d_cross + .03**2)) / ((m1_sq + m2_sq + .01**2) * (d1 + d2 + .03**2))
    return score.mean((1, 2, 3))


def color_gaussian(device, radius=5):
    offsets = torch.arange(-radius, radius + 1, device=device)
    gaussian = (-offsets.square() / (2 * 1.5**2)).exp()
    gaussian /= gaussian.sum()
    color_axis = (torch.arange(3, device=device)[:, None] + offsets).clamp_(0, 2)
    return torch.zeros(3, 3, device=device).scatter_add_(1, color_axis, gaussian.expand(3, -1))


def psnr(prediction, truth):
    mse = (prediction - truth).square().mean((1, 2, 3))
    return -10 * torch.log10(mse.clamp_min_(1e-12))


@torch.inference_mode()
def evaluate(args):
    rank, world, device = begin_ddp()
    # SSIM's local variance subtracts nearby FP32 values. Keep its convolutions in FP32.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.dataset == "sidd":
        split = json.loads((args.data / "split.json").read_text())
        capture_names = split["official_validation"]
        captures = [name for name in capture_names for _ in range(32)]
        if args.sidd_mat:
            from scipy.io import loadmat

            pairs = []
            for name in ("ValidationNoisyBlocksSrgb", "ValidationGtBlocksSrgb"):
                pixels = loadmat(args.sidd_mat / f"{name}.mat")[name]
                if pixels.dtype != np.uint8 or pixels.shape != (40, 32, 256, 256, 3):
                    raise ValueError(f"Unexpected SIDD validation blocks in {name}")
                pairs.append(pixels.reshape(-1, 256, 256, 3))

            def get_batch(ids):
                return [pixels[ids] for pixels in pairs]
        else:
            envs = [lmdb.open(str(args.validation / f"{name}_crops.lmdb"), readonly=True, lock=False)
                    for name in ("input", "gt")]
            txs = [env.begin() for env in envs]
            if any(tx.stat()["entries"] != len(captures) for tx in txs):
                raise ValueError(f"Expected {len(captures)} SIDD validation blocks")

            def get_batch(ids):
                return [decode(tx, ids) for tx in txs]
    else:
        root = args.siddplus
        manifest = json.loads((root / "validation.json").read_text())
        captures = [name for name in manifest["capture_ids"] for _ in range(manifest["blocks_per_capture"])]
        pairs = [np.load(root / f"{kind}.npy", mmap_mode="r") for kind in ("noisy", "clean")]
        if len(captures) != 1024 or len(set(captures)) != 32 or any(
            pixels.shape != (1024, 256, 256, 3) or pixels.dtype != np.uint8 for pixels in pairs
        ):
            raise ValueError("Expected 32 SIDD+ captures with 32 sRGB validation blocks each")

        def get_batch(ids):
            return [pixels[ids] for pixels in pairs]
    expected = len(captures)
    indices = list(range(rank, expected, world))
    kernel = gaussian_window(device)
    colors = color_gaussian(device) if args.ssim_mode == "volume" else None

    def measure(prediction, truth):
        structural = ssim(prediction, truth, kernel) if colors is None else volume_ssim(prediction, truth, kernel, colors)
        return torch.stack([psnr(prediction, truth), structural], dim=-1)

    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    split_hash = sha256((args.data / "split.json").read_bytes()).hexdigest()
    for path in args.runs:
        config = json.loads((path / "config.json").read_text())
        if config["split_sha256"] != split_hash:
            raise ValueError(f"Training and evaluation split differ for {path.name}")
        jobs.append((path.name, config["architecture"], config["original_range"], path / args.checkpoint, False))
    jobs.extend((name, arch, name in args.original_range_pretrained, Path(weights), True)
                for name, arch, weights in args.pretrained)
    for name, architecture, original_range, checkpoint_path, pretrained in jobs:
        start = time.monotonic()
        model = model_for(architecture, original_range)
        payload = read_checkpoint(checkpoint_path)
        model.load_state_dict(state_dict(payload), strict=True)
        model = model.eval().to(device=device, memory_format=torch.channels_last)
        local = []
        precision_delta = torch.zeros(2, dtype=torch.float32, device=device)
        for offset in range(0, len(indices), args.batch):
            batch = indices[offset:offset + args.batch]
            bad, good = [image_tensor(a, device) for a in get_batch(batch)]
            if args.tf32_model:
                torch.backends.cuda.matmul.allow_tf32 = True
                with torch.backends.cudnn.flags(enabled=True, allow_tf32=True):
                    prediction = model(bad).clamp_(0., 1.)
                torch.backends.cuda.matmul.allow_tf32 = False
            else:
                prediction = model(bad).clamp_(0., 1.)
            results = measure(prediction, good)
            if args.tf32_model and (offset == 0 or offset + args.batch >= len(indices)):
                exact = model(bad).clamp_(0., 1.)
                exact_scores = measure(exact, good)
                precision_delta = torch.maximum(precision_delta, (results - exact_scores).abs().amax(dim=0))
            scores = results.cpu().tolist()
            local.extend((i, captures[i], *values) for i, values in zip(batch, scores))
        if args.tf32_model:
            dist.reduce(precision_delta, dst=0, op=dist.ReduceOp.MAX)
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(local, gathered, dst=0)
        if rank == 0:
            rows = sorted(row for batch in gathered for row in batch)
            if [row[0] for row in rows] != list(range(expected)):
                raise ValueError("Incomplete per-block evaluation")
            scores = np.array([row[2:] for row in rows])
            report = dict(
                run=name, architecture=architecture, original_range=original_range,
                checkpoint=checkpoint_path.name if pretrained else args.checkpoint,
                step=0 if pretrained else payload["step"], split_sha256=split_hash,
                dataset=args.dataset, blocks=expected, captures=len(set(captures)), psnr_db=float(scores[:, 0].mean()),
                ssim=float(scores[:, 1].mean()), validation_loss_precision="float32",
                model_arithmetic="tf32" if args.tf32_model else "float32",
                ssim_method="sss-gaussian-replicate-11x11x11" if colors is not None else "rgb-gaussian-valid-11x11",
                elapsed_seconds=time.monotonic() - start,
            )
            with checkpoint_path.open("rb") as checkpoint_stream:
                digest = file_digest(checkpoint_stream, "sha256").hexdigest()
            report["weights_sha256" if pretrained else "checkpoint_sha256"] = digest
            if args.dataset == "sidd":
                report["sidd_source"] = "mat" if args.sidd_mat else "lmdb"
            if args.dataset == "siddplus":
                report["validation_mat_hashes"] = manifest["mat_hashes"]
            if args.tf32_model:
                report["max_sampled_tf32_difference"] = dict(zip(("psnr_db", "ssim"), precision_delta.tolist()))
            with (args.output / f"{name}.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("block", "capture", "psnr_db", "ssim"))
                writer.writerows(rows)
            write_json(args.output / f"{name}.json", report)
            print(json.dumps(report), flush=True)
        del model, payload
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--validation", type=Path, help="Directory with the SIDD validation LMDBs")
    parser.add_argument("--sidd-mat", type=Path, help="Directory with the official SIDD sRGB MAT files")
    parser.add_argument("--siddplus", type=Path, help="Directory with cached SIDD+ validation blocks")
    parser.add_argument("--dataset", choices=("sidd", "siddplus"), default="sidd")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", "--run", type=Path, nargs="+", default=[])
    parser.add_argument("--pretrained", nargs=3, action="append", default=[], metavar=("NAME", "ARCH", "WEIGHTS"))
    parser.add_argument("--original-range-pretrained", action="append", default=[], metavar="NAME",
                        help="Use the original 0..255 internal range for a pretrained RIDNet job")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--ssim-mode", choices=("rgb", "volume"), default="volume")
    parser.add_argument("--tf32-model", action="store_true", help="Use TF32 for convolutions and matmuls in the model")
    parser.add_argument("--checkpoint", default="latest.pt", help="Checkpoint path relative to each training run")
    args = parser.parse_args()
    if not args.runs and not args.pretrained:
        parser.error("Provide training runs or pretrained checkpoints")
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.dataset == "siddplus" and args.siddplus is None:
        parser.error("--dataset siddplus requires --siddplus")
    args.validation = args.validation or args.data / "val"
    if any(Path(name).name != name or arch not in {"ridnet", "mirnet", "restormer"}
           for name, arch, _ in args.pretrained):
        parser.error("--pretrained needs a local output name and a supported architecture")
    if set(args.original_range_pretrained) - {name for name, arch, _ in args.pretrained if arch == "ridnet"}:
        parser.error("--original-range-pretrained requires a matching pretrained RIDNet job")
    checkpoint = Path(args.checkpoint)
    if checkpoint.is_absolute() or ".." in checkpoint.parts or checkpoint.suffix != ".pt":
        parser.error("--checkpoint must be a relative .pt path inside a training run")
    evaluate(args)
