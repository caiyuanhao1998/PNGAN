# Noise Generation Training

This recipe trains the camera-conditioned PNGAN generator used in the [online demo](https://huggingface.co/spaces/CaiYuanhao/PNGAN). Run the commands from the repository root.

## Prepare the data

The released model was trained on a single RTX A5000 with Python 3.11, PyTorch 2.9.1 and CUDA mixed precision. For Python 3.11, install the training dependencies with `python -m pip install -r training/requirements.txt`. The project also provides a [Python 3.7 Conda environment](../PNGAN.yaml).

```shell
python -m training.prepare_sidd --output data/sidd
```

Preparation uses the 320 aligned training pairs from SIDD Medium sRGB. It samples 24 aligned 160 × 160 crops per pair and writes them under `data/sidd/train/{groundtruth,input}`. The source manifest preserves the scene, camera and ISO for all 7,680 pairs. To use an unpacked local copy, add `--source /path/to/SIDD_Medium_Srgb`. Rerunning preparation fills in missing crops. [SIDD dataset](https://abdokamel.github.io/sidd/) · [Pinned training split](https://huggingface.co/datasets/cdtrejo/sidd-medium-lmdb/tree/7815324edfedc64b3ca8ee59942e389317d05733/raw/train)

## Train and generate

```shell
python -m training.train --data data/sidd --output checkpoints/pngan
python inference.py --method pngan --weights checkpoints/pngan/generator.pt --input_dir ./datasets/SIDD/groundtruth --result_dir ./outputs/noisy --seed 0
```

| Stage | Released training settings | Output under `checkpoints/pngan/` |
| --- | --- | --- |
| [SMNet](../train_noise_generator.py) | 4,000 updates, 128 × 128 crops, batch 8, seed 2021. Gaussian input noise σ = 50/255, frozen RIDNet and ImageNet VGG16. | `smnet/generator.pt` |
| [Camera and ISO](../train_camera_noise.py) | 4,000 updates on an 8,000-step cosine schedule, 96 × 96 crops, batch 12, seed 3107. Backbone learning rate 0.0001. | `camera/generator.pt` |
| [Bayer texture](../train_camera_noise.py) | 6,000 updates with 2 × 2 Bayer phases, 96 × 96 crops, batch 12, seed 4109. Backbone learning rate 0.00006. | `bayer/generator.pt` |
| [Noise level without EXIF](../fit_blind_noise.py) | Fit 48 trees to the training crops and evaluate by holding out each of the 10 training scenes in turn. | `generator.pt`, `blind-fit.json` |

The released estimator achieved a leave-one-scene-out mean absolute error of 3.96 in 8-bit noise RMS. The same metric is written to `blind-fit.json`.

The first run downloads the frozen RIDNet and VGG16 weights. If you already have the original `ridnet.pt`, pass `--ridnet-weights /path/to/ridnet.pt`. [RIDNet checkpoint](https://github.com/GarrickZ2/Image-Denoising/blob/d9f54574c589e4a6be1dde04ca63242fca813caf/PNGAN/experiment/ridnet.pt)

After an interruption, rerun the same command with the same data and options. Each neural stage resumes from its own `training.pt`. To check the full workflow with two updates per neural stage, use `--smoke-test --output checkpoints/pngan-smoke`. Add `--device cpu` for a CPU run. A local subset for this check needs at least two distinct SIDD scenes for the final fit.

To train the paper’s setting-1 generator separately, run the SMNet stage for 700,000 updates. [PNGAN paper](https://arxiv.org/abs/2204.02844)

```shell
python train_noise_generator.py --data data/sidd/train --ridnet-weights /path/to/ridnet.pt --output checkpoints/setting1 --steps 700000 --amp
```
