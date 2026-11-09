# Modified from NVIDIA/structured-data-models (commit 30564cd): sdm/models/kumo/tabular/model.py
# (KumoTabular._load_from_pretrained). Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# Licensed under the Apache License, Version 2.0. See NOTICE.
"""Download a Kumo Tabular classifier checkpoint from Hugging Face, build the trimmed model,
load the weights. The checkpoint is a plain state dict (weights under OpenMDW-1.1), so it loads
with weights_only=True and needs no sdm package."""
import hashlib
import urllib.request
from pathlib import Path

import torch

from .model import CONFIGS, KumoTabular

REPO = "nvidia/Kumo-Tabular"
REVISION = "v1.0.1"
# size -> (file in the repo, sha256 = the file's LFS oid on Hugging Face)
CHECKPOINTS = {
    "small": ("small/classifier.pt", "1ff91f484e19021aaf7d9eff6cc07e6d95a60b4aaad473e83e2ab2c3bfd2b617"),
}

# State-dict entries that are not part of the inference architecture: none for the classifier.
IGNORED_KEYS: set[str] = set()


def checkpoint_url(size: str = "small") -> str:
    return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{CHECKPOINTS[size][0]}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_checkpoint(path: Path, url: str | None = None, sha256: str = CHECKPOINTS["small"][1]) -> Path:
    """Download the checkpoint unless it is there. The download is kept only when its sha256
    matches; a file already at `path` is trusted (check it with sha256_file)."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url or checkpoint_url(), tmp)
        got = sha256_file(tmp)
        if got != sha256:
            tmp.unlink()
            raise RuntimeError(f"{url}: sha256 {got}, expected {sha256}; the download was deleted")
        tmp.rename(path)
    return path


def load_model(path: Path, size: str = "small") -> KumoTabular:
    """Returns the model in eval mode. Downloads the checkpoint if missing."""
    state = torch.load(download_checkpoint(path, checkpoint_url(size), CHECKPOINTS[size][1]),
                       map_location="cpu", weights_only=True)
    for k in IGNORED_KEYS:
        del state[k]
    model = KumoTabular(**CONFIGS[size])
    model.load_state_dict(state, strict=True)
    return model.eval()
