"""Resolve published weights from the same Hub revision as their index."""

import json
from functools import lru_cache
from pathlib import Path


MODEL_REPO = 'CaiYuanhao/PNGAN'
MODEL_REVISION = 'a536be31ba4290d8b6997b2f66e1acc3e385f4d8'


@lru_cache(maxsize=1)
def _weight_files():
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(MODEL_REPO, 'config.json', revision=MODEL_REVISION)
    with open(path, encoding='utf-8') as index:
        return json.load(index)['weights']


def hub_checkpoint(key):
    """Download a named checkpoint or reuse its local Hugging Face cache."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL_REPO, _weight_files()[key], revision=MODEL_REVISION)


def read_checkpoint(path):
    """Read a published SafeTensors state dict or a training checkpoint on CPU."""
    if Path(path).suffix.lower() == '.safetensors':
        from safetensors.torch import load_file
        return load_file(str(path))
    import torch
    return torch.load(path, map_location='cpu')
