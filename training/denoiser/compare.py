"""Summarize paired SIDD gains with capture- and scene-cluster bootstrap intervals."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from .prepare import write_json


METRICS = ("psnr_db", "ssim")


def read_scores(path):
    with path.open(newline="") as stream:
        return {(int(row["block"]), row["capture"]): [float(row[k]) for k in METRICS]
                for row in csv.DictReader(stream)}


def by_group(rows, key):
    groups = defaultdict(list)
    for block, values in rows.items():
        groups[key(block)].append(values)
    return {name: np.mean(scores, axis=0) for name, scores in sorted(groups.items())}


def intervals(groups, sizes, rng, repeats):
    scores = np.array(list(groups.values()))
    weights = np.array([sizes[name] for name in groups])
    ids = rng.integers(len(scores), size=(repeats, len(scores)))
    draws = (scores[ids] * weights[ids, None]).sum(axis=1) / weights[ids].sum(axis=1, keepdims=True)
    return dict(zip(METRICS, np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()))


def compare(pairs, scores_dir, runs_dir, bootstrap_seed, dataset):
    rng = np.random.default_rng(bootstrap_seed)
    averaged = defaultdict(list)
    per_seed = []
    reference = set()
    for real, mixed in pairs:
        def read_config(run):
            return json.loads((runs_dir / run / "config.json").read_text())
        real_cfg, mixed_cfg = read_config(real), read_config(mixed)
        for key in ("seed", "architecture", "real_pool", "real_capture_ids", "patch", "steps", "split_sha256", "global_batch",
                    "world_size", "batch", "accumulation", "lr", "warmup", "ema", "initialization_sha256", "precision",
                    "full_precision_comm", "weight_decay", "original_range", "checkpoint", "objective",
                    "min_train_iso", "min_dev_iso", "focus_iso", "focus_fraction", "ema_update_scale"):
            default = {"objective": "l1", "min_train_iso": 0, "min_dev_iso": 0, "focus_fraction": 0.,
                       "ema_update_scale": 1.}.get(key)
            if real_cfg.get(key, default) != mixed_cfg.get(key, default):
                raise ValueError(f"Unmatched run setting {key} for {real} vs {mixed}")
        if real_cfg.get("focus_iso") and real_cfg["final_real_steps"] != mixed_cfg["final_real_steps"]:
            raise ValueError("Focused arms need the same schedule for their selected crops")
        if real_cfg["mix"] != 0 or mixed_cfg["mix"] <= 0:
            raise ValueError("Expected a real-only and a PNGAN-mixed arm")
        reports = [json.loads((scores_dir / f"{run}.json").read_text()) for run in (real, mixed)]
        for report in reports:
            if report["dataset"] != dataset or report["step"] != real_cfg["steps"]:
                raise ValueError("Expected the same dataset and budget endpoint for both arms")
        for key in ("model_arithmetic", "ssim_method", "sidd_source", "validation_mat_hashes"):
            if reports[0].get(key) != reports[1].get(key):
                raise ValueError(f"Unmatched evaluation setting {key} for {real} vs {mixed}")
        a, b = (read_scores(scores_dir / f"{run}.csv") for run in (real, mixed))
        expected = 1280 if dataset == "sidd" else 1024
        if a.keys() != b.keys() or len(a) != expected:
            raise ValueError(f"Expected {expected} matching {dataset} blocks for {real} and {mixed}")
        if reference and reference != set(a):
            raise ValueError("Matched runs cover different test sets")
        reference = set(a)
        deltas = {k: np.array(b[k]) - np.array(a[k]) for k in sorted(a)}
        for k, delta in deltas.items():
            averaged[k].append(delta)
        per_seed.append(dict(
            seed=real_cfg["seed"], real_run=real, mixed_run=mixed,
            real=dict(zip(METRICS, np.mean(list(a.values()), axis=0).tolist())),
            mixed=dict(zip(METRICS, np.mean(list(b.values()), axis=0).tolist())),
            delta=dict(zip(METRICS, np.mean(list(deltas.values()), axis=0).tolist())),
        ))
    average = {k: np.mean(v, axis=0) for k, v in averaged.items()}
    capture = by_group(average, lambda k: k[1])
    capture_sizes = {name: sum(k[1] == name for k in average) for name in capture}
    summary = dict(
        dataset=dataset, seeds=per_seed, captures=len(capture), blocks=len(average),
        total_mean_delta=dict(zip(METRICS, np.mean(list(average.values()), axis=0).tolist())),
        capture_95pct_interval=intervals(capture, capture_sizes, rng, 10000),
        positive_capture_psnr=int(sum(values[0] > 0 for values in capture.values())),
        per_capture_delta={name: dict(zip(METRICS, delta.tolist())) for name, delta in capture.items()},
    )
    if dataset == "sidd":
        def scene_key(key):
            return key[1].split("_")[1]

        scene = by_group(average, scene_key)
        scene_sizes = {name: sum(scene_key(k) == name for k in average) for name in scene}
        summary.update(scenes=len(scene), scene_95pct_interval=intervals(scene, scene_sizes, rng, 10000))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", required=True, metavar=("REAL", "MIX"))
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--dataset", choices=("sidd", "siddplus"), default="sidd")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=9167)
    args = parser.parse_args()
    summary = compare(args.pair, args.scores, args.runs, args.bootstrap_seed, args.dataset)
    write_json(args.output, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_capture_delta"}, indent=2), flush=True)
