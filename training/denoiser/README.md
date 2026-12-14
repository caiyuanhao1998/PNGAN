# Denoiser fine-tuning with PNGAN

Set up the repository [environment](../../README.md#create-environment), then run from its root on one node with eight CUDA GPUs.

```shell
python -m training.denoiser.prepare
torchrun --standalone --nproc-per-node=8 -m training.denoiser.train --output runs/restormer-pngan
torchrun --standalone --nproc-per-node=8 -m training.denoiser.evaluate --runs runs/restormer-pngan --output runs/sidd
```

Preparation extracts the frozen SIDD Medium crops, reconstructs the published PNGAN banks, and fetches the official Restormer initialization and SIDD validation pairs. It verifies the array and validation file checksums. Use `--paired-crops data/sidd` to reuse the 160-pixel crops from [generator training](../README.md). Use `--sidd-source PATH` to work from an extracted copy of SIDD Medium sRGB. For a different output directory, pass that path to training and evaluation with `--data`. [Dataset and manifests](https://huggingface.co/datasets/CaiYuanhao/PNGAN-Noise-Pairs)

The default recipe uses seed 2027, two 128 × 128 patches per GPU, global batch size 16, BF16, L1 loss and EMA with decay 0.99. It samples six calibrated PNGAN pairs and ten real SIDD pairs per update for the first 850 steps. The last 150 steps use real pairs. The starting weights come from the [authors' real-denoising release](https://github.com/swz30/Restormer/releases/tag/v1.0).

Use `--batch 1 --accumulation 2` to hold the global batch size at 16 with a smaller microbatch, or add `--checkpoint` for activation checkpointing. Use `--architecture mirnet` or `--architecture ridnet` and pass the corresponding initialization through `--init` to compare architectures. Add `--original-range` for the official RIDNet weights that use the 0–255 internal range.

If NCCL reports an out-of-memory error during initialization, try prefixing `torchrun` with `NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0`.

## Matched real-only comparison

Run the real-only arm with `--mix 0` and repeat both arms with `--seed 2021`.

```shell
torchrun --standalone --nproc-per-node=8 -m training.denoiser.train --mix 0 --output runs/restormer-real
torchrun --standalone --nproc-per-node=8 -m training.denoiser.evaluate --tf32-model \
  --runs runs/restormer-real runs/restormer-pngan --output runs/sidd-paired
python -m training.denoiser.compare --scores runs/sidd-paired \
  --pair restormer-real restormer-pngan --output runs/sidd-comparison.json
```

Add a second `--pair REAL MIXED` when both seeds have been scored at the same endpoint. The evaluator averages per-block RGB PSNR and SSIM over the 1,280 labeled SIDD sRGB validation blocks. Pass `--pretrained baseline restormer data/denoiser/restormer-baseline.pth` to include the authors' checkpoint. For SIDD+, prepare the official sRGB MAT files with `python -m training.denoiser.prepare_siddplus PATH` and evaluate with `--dataset siddplus --siddplus PATH`. [SIDD+ validation files](https://bit.ly/siddplus_data)

| Restormer | SIDD validation PSNR | SSIM |
| --- | ---: | ---: |
| Original weights, FP32 | 40.01557 dB | 0.960295 |
| PNGAN mix, seed 2027, step 1,000 EMA, FP32 | **40.04449 dB** | **0.960542** |

The matched two-seed difference is **+0.03081 dB** on SIDD. The 95% capture-level bootstrap interval is **[+0.00047, +0.06830] dB** and the scene-level interval is **[−0.00820, +0.08169] dB**. The paired difference on SIDD+ is **−0.01743 dB**. [FP32 scores](https://huggingface.co/CaiYuanhao/PNGAN/blob/main/restormer/sidd-fp32.json) · [SIDD paired scores](https://huggingface.co/CaiYuanhao/PNGAN/blob/main/restormer/sidd-paired.json) · [SIDD+ paired scores](https://huggingface.co/CaiYuanhao/PNGAN/blob/main/restormer/siddplus-paired.json)

## Offline noise banks

The default `sidd_160` data includes both `pngan-matched` and `pngan-calibrated`. To test the wider crops, prepare with `--config sidd_288 --output data/denoiser-wide`. To use DIV2K, prepare with `--config div2k_residual --div2k-archive DIV2K_train_HR.zip --output data/denoiser-div2k`, then train with `--data data/denoiser-div2k --bank pngan-div2k-calibrated`. [DIV2K training archive](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip)

To regenerate the bank from the frozen generator, copy the prepared `clean.npy`, `real.npy` and `split.json` to a fresh data directory, then run the following.

```shell
hf download CaiYuanhao/PNGAN pngan-generator.pt --local-dir pre-trained
torchrun --standalone --nproc-per-node=8 -m training.denoiser.synthesize \
  --data data/regenerate --weights pre-trained/pngan-generator.pt
python -m training.denoiser.calibrate_bank --data data/regenerate
```

Use `--draws 1` for the wide crops. For DIV2K, also copy `div2k-clean.npy` and `div2k-clean.json`, set `--variant pngan-div2k` during generation, and use `--source-bank pngan-div2k --bank pngan-div2k-calibrated` during calibration. The published banks are the checksum-verified inputs used for the reported runs.
