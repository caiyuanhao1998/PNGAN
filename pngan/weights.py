"""Resolve published weights from the same Hub revision as their index."""

import json
from functools import lru_cache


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
