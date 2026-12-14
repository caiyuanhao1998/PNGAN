"""Train matched real-only and PNGAN mixed denoisers with torchrun."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
from torch.nn.functional import l1_loss
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint

from networks.MIRNet_model import MIRNet
from networks.RIDNet.ridnet import RIDNET
from networks.Restormer_model import Restormer
from pngan.weights import read_checkpoint
from .prepare import BASELINE, DEFAULT_DATA, write_json


class CheckpointedSequential(nn.Sequential):
    def forward(self, x):
        for block in self:
            x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=False)
        return x


def model_for(architecture, original_range=False):
    if architecture == "ridnet":
        model = RIDNET(original_rgb_range=original_range)
        model.sub_mean.requires_grad_(False)
        model.add_mean.requires_grad_(False)
        return model
    if architecture == "mirnet":
        return MIRNet()
    return Restormer(LayerNorm_type="BiasFree")


def state_dict(checkpoint_data):
    for name in ("ema", "params_ema", "params", "state_dict", "model"):
        if name in checkpoint_data:
            checkpoint_data = checkpoint_data[name]
            break
    return {k.removeprefix("module."): v for k, v in checkpoint_data.items()}


def enable_checkpointing(model, architecture):
    if architecture == "ridnet":
        raise ValueError("Use a smaller per-GPU batch or accumulation for RIDNet")
    for name, child in model.named_children():
        if isinstance(child, nn.Sequential):
            setattr(model, name, CheckpointedSequential(*child.children()))


def begin_ddp():
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dist.init_process_group("nccl", device_id=device)
    return rank, dist.get_world_size(), device


def few_captures(records):
    rng = random.Random(4430921)
    captures = sorted({r["capture"] for r in records if r["split"] == "train"})
    chosen = []
    seen_scenes = set()
    for camera in ("G4", "GP", "IP", "N6", "S6"):
        available = [c for c in captures if c.split("_")[2] == camera]
        available.sort(key=lambda c: (int(c.split("_")[3]), c))
        half = len(available) // 2
        for pool in (available[:half], available[half:]):
            new_scene = [c for c in pool if c.split("_")[1] not in seen_scenes]
            capture = rng.choice(new_scene or pool)
            chosen.append(capture)
            seen_scenes.add(capture.split("_")[1])
    return sorted(chosen)


class TrainingPairs:
    def __init__(self, args):
        self.clean = np.load(args.data / "clean.npy", mmap_mode="r")
        self.real = np.load(args.data / "real.npy", mmap_mode="r")
        self.split_path = args.data / "split.json"
        split = json.loads(self.split_path.read_text())
        records = split["records"]
        iso = [int(r["profile"].split("-")[1]) for r in records]
        self.full = [i for i, row in enumerate(records) if row["split"] == "train"]
        allowed = set(few_captures(records) if args.real_pool == "few" else split["limited_real_captures"])
        self.allowed = self.full if args.real_pool == "full" else [i for i in self.full if records[i]["capture"] in allowed]
        self.allowed = [i for i in self.allowed if iso[i] >= args.min_train_iso]
        self.internal_positions = np.array([j for j, i in enumerate(self.full) if iso[i] >= args.min_train_iso])
        self.development = [i for i, row in enumerate(records)
                            if row["split"] == "development" and iso[i] >= args.min_dev_iso
                            and int(row["name"][-6:-4]) % args.dev_stride == 0]
        if not self.allowed or not self.development:
            raise ValueError("The ISO floor must leave real training and development crops")
        self.allowed = np.array(self.allowed)
        self.focus_positions = None
        if args.focus_iso:
            low, high = args.focus_iso
            allowed_ids = set(self.allowed)
            self.focus_positions = np.array([j for j, i in enumerate(self.full) if i in allowed_ids and low <= iso[i] <= high])
            if not len(self.focus_positions):
                raise ValueError("No training crops meet the focused ISO range")
        self.synthetic = None
        self.bank_meta = None
        self.extra_clean = None
        if args.mix:
            bank_path = args.data / f"{args.bank}.npy"
            self.bank_meta = json.loads(bank_path.with_suffix(".json").read_text())
            if "external_clean" in self.bank_meta:
                if self.bank_meta["split_sha256"] != sha256(self.split_path.read_bytes()).hexdigest():
                    raise ValueError("Synthetic camera profiles differ from the frozen SIDD training split")
                if args.min_train_iso or args.focus_iso:
                    raise ValueError("ISO-based selection requires matched real and synthetic crops")
                self.extra_clean = np.load(args.data / self.bank_meta["external_clean"], mmap_mode="r")
            elif self.bank_meta["train_indices"] != self.full:
                raise ValueError("Synthetic bank does not match the frozen SIDD training split")
            self.synthetic = np.load(bank_path, mmap_mode="r")
        self.extra_count = len(self.full) if self.extra_clean is None else len(self.extra_clean)
        if self.synthetic is not None and self.extra_count != self.synthetic.shape[1]:
            raise ValueError("Synthetic and clean bank lengths differ")
        if self.clean.shape != self.real.shape:
            raise ValueError("Real and clean arrays must have the same shape")
        if max(args.patch, args.dev_patch) > min(self.clean.shape[1:3]):
            raise ValueError("Requested crop exceeds the cached real patch dimensions")
        if self.synthetic is not None and self.synthetic.shape[2:] != self.clean.shape[1:]:
            raise ValueError("Synthetic and real banks must have matching spatial dimensions")
        if args.synthetic_anchor and self.extra_clean is not None:
            raise ValueError("Residual mixing requires synthetic and real noise for the same clean crop")
        self.crop = args.patch
        self.dev_crop = args.dev_patch
        self.noise_strength = args.synthetic_strength
        self.anchor = args.synthetic_anchor
        self.anchor_block = args.synthetic_anchor_block

    def sample(self, rng, use_synthetic, focus=None):
        count = len(use_synthetic)
        clean = np.empty((count, self.crop, self.crop, 3), dtype=np.uint8)
        noisy = np.empty_like(clean)
        indices = rng.choice(self.allowed, count)
        if self.extra_clean is None and len(self.internal_positions) < self.extra_count:
            extra = rng.choice(self.internal_positions, size=count)
        else:
            extra = rng.integers(self.extra_count, size=count)
        if focus is not None:
            extra[focus] = rng.choice(self.focus_positions, size=focus.sum())
            indices[focus] = [self.full[j] for j in extra[focus]]
        max_offset = self.clean.shape[1] - self.crop
        ys, xs = rng.integers(max_offset + 1, size=(2, count))
        transforms = rng.integers(8, size=count)
        draws = rng.integers(self.synthetic.shape[0], size=count) if self.synthetic is not None else None
        for i, (index, y, x, transform) in enumerate(zip(indices, ys, xs, transforms)):
            crop = (slice(y, y + self.crop), slice(x, x + self.crop))
            if use_synthetic[i]:
                bad = self.synthetic[draws[i], extra[i]][crop]
                if self.extra_clean is None:
                    source_index = self.full[extra[i]]
                    good = self.clean[source_index][crop]
                    if self.anchor:
                        original = self.real[source_index][crop].astype(np.float32) - good
                        generated = bad.astype(np.float32) - good
                        if self.anchor_block:
                            side = self.anchor_block
                            shape = (self.crop // side, side, self.crop // side, side, 3)
                            orig_tiles, gen_tiles = original.reshape(shape), generated.reshape(shape)
                            mean = orig_tiles.mean(axis=(1, 3), keepdims=True)
                            gen_mean = gen_tiles.mean(axis=(1, 3), keepdims=True)
                            residual = mean + math.sqrt(self.anchor) * (orig_tiles - mean)
                            residual += math.sqrt(1 - self.anchor) * (gen_tiles - gen_mean)
                            residual = residual.reshape(original.shape)
                        else:
                            mean = original.mean(axis=(0, 1), keepdims=True)
                            residual = mean + math.sqrt(self.anchor) * (original - mean)
                            residual += math.sqrt(1 - self.anchor) * (generated - mean)
                        bad = np.rint(good + residual).clip(0, 255).astype(np.uint8)
                else:
                    good = self.extra_clean[extra[i]][crop]
            else:
                bad = self.real[index][crop]
                good = self.clean[index][crop]
            if use_synthetic[i] and self.noise_strength != 1:
                strength = self.noise_strength
                bad = np.rint((1 - strength) * good + strength * bad).clip(0, 255).astype(np.uint8)
            if transform & 1:
                good, bad = good[::-1], bad[::-1]
            if transform & 2:
                good, bad = good[:, ::-1], bad[:, ::-1]
            if transform & 4:
                good, bad = good.transpose(1, 0, 2), bad.transpose(1, 0, 2)
            clean[i], noisy[i] = good, bad
        return noisy, clean

    def dev_batch(self, ids):
        offset = (self.clean.shape[1] - self.dev_crop) // 2
        part = slice(offset, offset + self.dev_crop)
        return self.real[ids, part, part], self.clean[ids, part, part]


def image_tensor(batch, device):
    return torch.from_numpy(batch).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32).mul_(1 / 255)


@torch.inference_mode()
def dev_score(model, pairs, rank, world, device, batch_size):
    model.eval()
    ids = pairs.development[rank::world]
    stats = torch.zeros(2, dtype=torch.float64, device=device)
    for start in range(0, len(ids), batch_size):
        bad, good = (image_tensor(a, device) for a in pairs.dev_batch(ids[start:start + batch_size]))
        mse = (model(bad).clamp_(0, 1) - good).square().mean((1, 2, 3))
        stats[0] += (-10 * torch.log10(mse.clamp_min(1e-12))).double().sum()
        stats[1] += len(bad)
    dist.all_reduce(stats)
    return (stats[0] / stats[1]).item()


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".partial")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args):
    rank, world, device = begin_ddp()
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = TrainingPairs(args)
    metadata = dict(
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
           if (k, v) not in (("synthetic_anchor", 0.), ("synthetic_anchor_block", 0),
                             ("objective", "l1"), ("min_train_iso", 0), ("min_dev_iso", 0),
                             ("focus_fraction", 0.), ("focus_iso", None))},
        world_size=world, global_batch=world * args.batch * args.accumulation,
        train_real_crops=len(pairs.allowed), development_crops=len(pairs.development),
        split_sha256=sha256(pairs.split_path.read_bytes()).hexdigest(), torch_version=str(torch.__version__),
        generator_sha256=pairs.bank_meta["weights_sha256"] if pairs.bank_meta else None,
        initialization_sha256=sha256(args.init.read_bytes()).hexdigest() if args.init else None,
    )
    if args.real_pool == "few" or args.min_train_iso:
        rows = json.loads(pairs.split_path.read_text())["records"]
        metadata["real_capture_ids"] = sorted({rows[i]["capture"] for i in pairs.allowed})
    if args.bank == "gaussian-matched" and args.mix:
        metadata["calibration_reference_sha256"] = metadata.pop("generator_sha256")
        metadata["generator_sha256"] = None
    meta_path = args.output / "config.json"
    if rank == 0:
        if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
            raise ValueError(f"Training configuration differs from {meta_path}")
        write_json(meta_path, metadata)
        print(json.dumps(metadata, sort_keys=True), flush=True)
    torch.manual_seed(args.seed)
    model = model_for(args.architecture, args.original_range)
    if args.init:
        model.load_state_dict(state_dict(read_checkpoint(args.init)), strict=True)
    elif not args.original_range:
        head = model.tail if args.architecture == "ridnet" else (model.conv_out if args.architecture == "mirnet" else model.output)
        nn.init.zeros_(head.weight)
        if head.bias is not None:
            nn.init.zeros_(head.bias)
    ema = deepcopy(model).eval().requires_grad_(False).to(device=device, memory_format=torch.channels_last)
    if args.checkpoint:
        enable_checkpointing(model, args.architecture)
    model = model.to(device=device, memory_format=torch.channels_last)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, fused=True)
    latest = args.output / "latest.pt"
    history = []
    step = 0
    best = -math.inf
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"], strict=True)
        ema.load_state_dict(saved["ema"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        step, best, history = saved["step"], saved["best"], saved["history"]
        del saved
    elif args.init:
        initial_score = dev_score(ema, pairs, rank, world, device, args.dev_batch)
        history.append(dict(step=0, dev_psnr_db=initial_score, elapsed_seconds=0.))
        if rank == 0:
            print(f"development before fine-tuning PSNR {initial_score:.6f} dB", flush=True)
    ddp = DistributedDataParallel(
        model, device_ids=[rank], broadcast_buffers=False, gradient_as_bucket_view=True,
        find_unused_parameters=args.architecture == "mirnet",
    )
    if not args.full_precision_comm:
        ddp.register_comm_hook(None, bf16_compress_hook)
    effective_batch = metadata["global_batch"]
    number_mixed = round(args.mix * effective_batch)
    if args.mix and not 0 < number_mixed < effective_batch:
        raise ValueError("The mixture must contain at least one sample from each source per global batch")
    number_focused = round(args.focus_fraction * effective_batch)
    if args.focus_fraction and not 0 < number_focused < effective_batch:
        raise ValueError("The focused ISO range must contribute some of each global batch")
    autocast = torch.bfloat16 if args.precision == "bf16" else torch.float32
    loss_history = torch.zeros((), device=device)
    start = time.monotonic()
    entry_step = step
    raw_parameters = list(model.parameters())
    ema_parameters = list(ema.parameters())
    while step < args.steps:
        step += 1
        phase = (step - args.warmup) / max(1, args.steps - args.warmup)
        multiplier = step / args.warmup if step <= args.warmup else .1 + .45 * (1 + math.cos(math.pi * phase))
        optimizer.param_groups[0]["lr"] = args.lr * multiplier
        optimizer.zero_grad(set_to_none=True)
        use_synthetic = np.zeros(effective_batch, dtype=bool)
        focus = None
        if (number_mixed or number_focused) and step <= args.steps - args.final_real_steps:
            rng = np.random.default_rng([args.seed, step, 2112])
            selected = rng.choice(effective_batch, number_focused or number_mixed, replace=False)
            if number_focused:
                focus = np.zeros(effective_batch, dtype=bool)
                focus[selected] = True
            if number_mixed:
                use_synthetic[selected] = True
        for micro in range(args.accumulation):
            low = (micro * world + rank) * args.batch
            rng = np.random.default_rng([args.seed, step, micro, rank])
            part = slice(low, low + args.batch)
            noisy, clean = pairs.sample(rng, use_synthetic[part], None if focus is None else focus[part])
            noisy, clean = image_tensor(noisy, device), image_tensor(clean, device)
            sync = nullcontext() if micro + 1 == args.accumulation else ddp.no_sync()
            with sync:
                with torch.autocast("cuda", dtype=autocast, enabled=args.precision == "bf16"):
                    prediction = ddp(noisy)
                prediction = prediction.float()
                loss = l1_loss(prediction, clean)
                if args.objective == "l1-logmse":
                    mse = (prediction - clean).square().mean((1, 2, 3))
                    loss = .75 * loss + .0025 * (1 + mse / 1e-5).log().mean()
                loss = loss / args.accumulation
                loss.backward()
            loss_history.add_(loss.detach())
        grad = torch.nn.utils.clip_grad_norm_(trainable, 1.)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_parameters, raw_parameters, 1 - args.ema)
        if step % args.log_every == 0 or step == args.steps:
            dist.all_reduce(loss_history, op=dist.ReduceOp.AVG)
            if rank == 0:
                elapsed = time.monotonic() - start
                average = float(loss_history) / min(args.log_every, step - entry_step)
                if not math.isfinite(average):
                    raise FloatingPointError(f"Non-finite loss at update {step}")
                print(f"{step}/{args.steps} {args.objective} {average:.6f}, grad {float(grad):.4f}, "
                      f"{(step - entry_step) / elapsed:.2f} steps/s, "
                      f"{torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB rank 0 peak", flush=True)
            loss_history.zero_()
        if step % args.eval_every == 0 or step == args.steps:
            score = dev_score(ema, pairs, rank, world, device, args.dev_batch)
            row = dict(step=step, dev_psnr_db=score, elapsed_seconds=time.monotonic() - start)
            history.append(row)
            if rank == 0:
                print(f"development {step}/{args.steps} PSNR {score:.6f} dB", flush=True)
                ema_state = {"step": step, "ema": ema.state_dict(), "dev_psnr_db": score}
                if args.init and step < args.steps:
                    snapshots = args.output / "checkpoints"
                    snapshots.mkdir(exist_ok=True)
                    save_checkpoint(snapshots / f"step-{step:06d}.pt", ema_state)
                if score > best:
                    best = score
                    save_checkpoint(args.output / "best.pt", ema_state)
                save_checkpoint(latest, dict(step=step, model=model.state_dict(), ema=ema.state_dict(),
                                             optimizer=optimizer.state_dict(), best=best, history=history))
                write_json(args.output / "development.json", history)
            dist.barrier()
    dist.destroy_process_group()


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("ridnet", "mirnet", "restormer"), default="restormer")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-pool", choices=("few", "limited", "full"), default="full")
    parser.add_argument("--min-train-iso", type=int, default=0)
    parser.add_argument("--min-dev-iso", type=int, default=0)
    parser.add_argument("--focus-iso", type=int, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--focus-fraction", type=float, default=0.)
    parser.add_argument("--mix", type=float, default=.375)
    parser.add_argument("--bank", default="pngan-calibrated")
    parser.add_argument("--synthetic-strength", type=float, default=1.)
    parser.add_argument("--synthetic-anchor", type=float, default=0.,
                        help="Fraction of residual variance drawn from the paired real crop")
    parser.add_argument("--synthetic-anchor-block", type=int, default=0,
                        help="Preserve real residual means within blocks of this size")
    parser.add_argument("--final-real-steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--patch", type=int, default=128)
    parser.add_argument("--batch", type=int, default=2, help="Patches per GPU per microbatch")
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=80)
    parser.add_argument("--ema", type=float, default=.99)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--precision", choices=("bf16", "float32"), default="bf16")
    parser.add_argument("--objective", choices=("l1", "l1-logmse"), default="l1")
    parser.add_argument("--full-precision-comm", action="store_true")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--init", type=Path, help="Initialize from a local model checkpoint")
    initialization.add_argument("--scratch", dest="init", action="store_const", const=False,
                                help="Initialize a new model")
    parser.add_argument("--original-range", action="store_true", help="Use the official RIDNet 0..255 internal range")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--dev-stride", type=int, default=6)
    parser.add_argument("--dev-patch", type=int, default=128)
    parser.add_argument("--dev-batch", type=int, default=2)
    args = parser.parse_args()
    if not (args.data / "split.json").is_file():
        parser.error(f"Prepare the training data first with python -m training.denoiser.prepare --output {args.data}")
    if args.init is None and args.architecture == "restormer":
        args.init = args.data / BASELINE
    elif args.init is False:
        args.init = None
    if args.init and not args.init.is_file():
        parser.error(f"Missing initialization checkpoint {args.init}")
    if not 0 <= args.mix < 1 or not 0 <= args.final_real_steps < args.steps:
        parser.error("Expected at least one real sample in the mixture and a valid real-only finishing phase")
    if min(args.patch, args.dev_patch) < 8 or args.patch % 8 or args.dev_patch % 8:
        parser.error("Crop sizes must be positive multiples of eight")
    if min(args.batch, args.accumulation, args.eval_every, args.log_every, args.dev_stride, args.dev_batch) < 1:
        parser.error("Batch sizes and intervals must be positive")
    if not 0 <= args.warmup < args.steps or args.lr <= 0 or not 0 <= args.ema < 1 or args.synthetic_strength <= 0:
        parser.error("Check the learning rate, warm-up, EMA decay and synthetic noise strength")
    if not 0 <= args.synthetic_anchor < 1 or (args.synthetic_anchor and not args.mix):
        parser.error("The synthetic anchor requires a mixture and a fraction in [0, 1)")
    if args.synthetic_anchor_block and (not args.synthetic_anchor or args.synthetic_anchor_block < 2
                                        or args.patch % args.synthetic_anchor_block):
        parser.error("The residual block size must divide the patch size and requires a synthetic anchor")
    if min(args.min_train_iso, args.min_dev_iso) < 0:
        parser.error("ISO floors must be nonnegative")
    if args.focus_iso:
        low, high = args.focus_iso
        if not args.min_train_iso <= low <= high or not 0 < args.focus_fraction < 1:
            parser.error("Specify a nonempty focused ISO range above the training floor and a positive batch fraction")
        if args.mix not in (0, args.focus_fraction):
            parser.error("Focused samples must all be real or all come from the matched synthetic bank")
    elif args.focus_fraction:
        parser.error("A focused batch fraction requires an ISO range")
    if args.original_range and (args.architecture != "ridnet" or not args.init):
        parser.error("The original RIDNet input range requires its pretrained weights")
    return args


if __name__ == "__main__":
    train(options())
