"""Render a fixed bank of PNGAN sRGB noise from training clean crops."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from pngan.camera_smnet import CameraSMNet
from .prepare import DEFAULT_DATA, write_json


def synthesize(args):
    rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    device = torch.device("cuda", rank)
    split_file = args.data / "split.json"
    records = json.loads(split_file.read_text())["records"]
    train_indices = [i for i, record in enumerate(records) if record["split"] == "train"]
    torch.backends.cudnn.allow_tf32 = True
    payload = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = CameraSMNet.from_state(payload["modelG"])
    camera_profiles = {}
    for index in train_indices:
        name = records[index]["profile"]
        if name not in camera_profiles:
            camera_profiles[name] = model.resolve_profile(name)
    model = model.eval().to(device=device, memory_format=torch.channels_last)
    for variant in args.variant:
        external = variant == "pngan-div2k"
        clean = np.load(args.data / ("div2k-clean.npy" if external else "clean.npy"), mmap_mode="r")
        indices = list(range(len(clean))) if external else train_indices
        target = args.data / f"{variant}.npy"
        settings_path = target.with_suffix(".json")
        settings = dict(
            weights_sha256=sha256(args.weights.read_bytes()).hexdigest(),
            variant=variant, seed=args.seed, draws=args.draws, generator_step=payload["step"],
        )
        if external:
            settings.update(external_clean="div2k-clean.npy", clean_count=len(clean),
                            split_sha256=sha256(split_file.read_bytes()).hexdigest(),
                            clean_manifest_sha256=sha256((args.data / "div2k-clean.json").read_bytes()).hexdigest())
        else:
            settings["train_indices"] = train_indices
        shape = (args.draws, len(indices), *clean.shape[1:])
        temporary = target.with_name(f"{variant}.partial.npy")
        if settings_path.exists():
            if json.loads(settings_path.read_text()) != settings or np.load(target, mmap_mode="r").shape != shape:
                raise ValueError(f"Incompatible PNGAN bank {target}")
            if rank == 0:
                print(f"Reusing {target}", flush=True)
            continue
        if rank == 0:
            np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=shape).flush()
        dist.barrier()
        output = np.lib.format.open_memmap(temporary, mode="r+")
        rng = np.random.default_rng(args.seed)
        profiles = [camera_profiles[records[index]["profile"]] for index in train_indices]
        if variant == "pngan-shuffled":
            profiles = [profiles[i] for i in rng.permutation(len(indices))]
        shard = list(range(rank, len(indices), dist.get_world_size()))
        for draw in range(args.draws):
            draw_profiles = [profiles[i] for i in rng.integers(len(profiles), size=len(indices))] if external else profiles
            for offset in range(0, len(shard), args.batch):
                local = shard[offset:offset + args.batch]
                batch = torch.from_numpy(clean[[indices[i] for i in local]].copy()).permute(0, 3, 1, 2).float() / 255
                seeds = [torch.Generator().manual_seed(args.seed + i + draw * len(indices)) for i in local]
                white = torch.cat([torch.randn((1, *batch.shape[1:]), generator=g) for g in seeds], dim=0)
                packed = torch.cat((batch, white), dim=1).to(device=device, memory_format=torch.channels_last)
                selection = [(p, p, 0.) if isinstance(p, int) else p for p in (draw_profiles[i] for i in local)]
                conditioned = torch.tensor(selection, device=device, dtype=torch.float32)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    noisy = model(packed, profile=conditioned)
                output[draw, local] = noisy.mul(255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
                if rank == 0 and (offset // args.batch + 1) % 20 == 0:
                    print(f"{variant} draw {draw + 1}/{args.draws} rank 0 {offset + len(local)}/{len(shard)}", flush=True)
        output.flush()
        del output
        dist.barrier()
        if rank == 0:
            temporary.replace(target)
            write_json(settings_path, settings)
            print(f"Wrote {args.draws * len(indices)} PNGAN noisy crops to {target}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20210930)
    parser.add_argument("--variant", choices=("pngan-matched", "pngan-shuffled", "pngan-div2k"), nargs="+",
                        default=["pngan-matched"])
    args = parser.parse_args()
    if min(args.batch, args.draws) < 1 or args.seed < 0:
        parser.error("Batch and draw counts must be positive, and the seed must be nonnegative")
    synthesize(args)
