"""Resolve published weights from the same Hub revision as their index."""

import json
from functools import lru_cache
from pathlib import Path


MODEL_REPO = 'CaiYuanhao/PNGAN'
MODEL_REVISION = '4e752f5b55805ad8420c08560cdc6fe3a0127c25'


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
    import torch

    if Path(path).suffix.lower() == '.safetensors':
        if not hasattr(torch, 'frombuffer'):  # PyTorch 1.7 in PNGAN.yaml
            from safetensors.numpy import load_file as load_arrays
            return {key: torch.from_numpy(array) for key, array in load_arrays(str(path)).items()}
        from safetensors.torch import load_file
        return load_file(str(path))
    return torch.load(path, map_location='cpu')
