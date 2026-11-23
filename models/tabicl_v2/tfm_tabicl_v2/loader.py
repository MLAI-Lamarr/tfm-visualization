# Modified from soda-inria/tabicl 2.2.0: src/tabicl/_sklearn/classifier.py and regressor.py
# (_load_model). Copyright (c) 2025, Soda team @ Inria. BSD 3-Clause License. See NOTICE.
"""Download a TabICLv2 checkpoint (classifier or regressor) from Hugging Face, build the trimmed
model, load the weights (strict). A checkpoint is {"config", "state_dict"} of plain tensors and
data, so it loads with weights_only=True and needs no tabicl package."""
import hashlib
import urllib.request
from pathlib import Path

import torch

REPO = "jingang/TabICL"
REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
# task -> (file in the repo, sha256 = the file's LFS oid on Hugging Face)
CHECKPOINTS = {
    "classifier": ("tabicl-classifier-v2-20260212.ckpt",
                   "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"),
    "regressor": ("tabicl-regressor-v2-20260212.ckpt",
                  "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"),
}

# State-dict entries that are not part of the inference architecture (a KeyError if they vanish).
IGNORED_KEYS: dict[str, set[str]] = {"classifier": set(), "regressor": set()}


def checkpoint_url(variant: str) -> str:
    return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{CHECKPOINTS[variant][0]}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_checkpoint(path: Path, url: str, sha256: str) -> Path:
    """Download the checkpoint unless it is there. The download is kept only when its sha256
    matches; a file already at `path` is trusted (check it with sha256_file)."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        got = sha256_file(tmp)
        if got != sha256:
            tmp.unlink()
            raise RuntimeError(f"{url}: sha256 {got}, expected {sha256}; the download was deleted")
        tmp.rename(path)
    return path


def load_checkpoint(path: Path, variant: str) -> dict:
    """The checkpoint's {"config", "state_dict"}; downloads it if missing."""
    path = download_checkpoint(path, checkpoint_url(variant), CHECKPOINTS[variant][1])
    return torch.load(path, map_location="cpu", weights_only=True)


def load_model(path: Path, variant: str):
    """Returns the model in eval mode. Downloads the checkpoint if missing."""
    from .model import TabICL, check_config  # written with the port (step 2)

    checkpoint = load_checkpoint(path, variant)
    state = checkpoint["state_dict"]
    for k in IGNORED_KEYS[variant]:
        del state[k]
    model = TabICL(**check_config(checkpoint["config"]))
    model.load_state_dict(state, strict=True)
    return model.eval()
