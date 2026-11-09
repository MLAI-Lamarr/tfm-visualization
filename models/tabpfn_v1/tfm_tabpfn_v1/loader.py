# Modified from automl/TabPFN (tabpfn_v1 branch): tabpfn/scripts/model_builder.py
# (load_model_only_inference) and the checkpoint download in transformer_prediction_interface.py.
# Copyright 2022 The University of Freiburg. Licensed under the Apache License, Version 2.0.
"""Download the TabPFN v1 checkpoint, build the trimmed model from its config, load the weights.

The checkpoint is a (model_state, optimizer_state, config) tuple of tensors and plain data,
so it loads with weights_only=True and needs no TabPFN package.
"""
import hashlib
import urllib.request
from pathlib import Path

import torch

from .model import TransformerModel

CHECKPOINT_NAME = "prior_diff_real_checkpoint_n_0_epoch_42.cpkt"
CHECKPOINT_URL = f"https://github.com/automl/TabPFN/raw/tabpfn_v1/tabpfn/models_diff/{CHECKPOINT_NAME}"
# sha256 of the released file (103350223 bytes; its git blob 54637234840a3dcddac71634f7acb64c5aeb1ea4
# matches the tabpfn_v1 branch of automl/TabPFN, now PriorLabs/TabPFN)
CHECKPOINT_SHA256 = "3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392"

# State-dict entries that are not part of the inference architecture.
IGNORED_KEYS = {"criterion.weight"}  # CrossEntropyLoss weight buffer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_checkpoint(path: Path, url: str = CHECKPOINT_URL, sha256: str = CHECKPOINT_SHA256) -> Path:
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


def check_config(config: dict) -> None:
    """The trimmed model only implements the branches this checkpoint uses."""
    assert config["efficient_eval_masking"], "only efficient eval masking is implemented"
    assert not config.get("canonical_y_encoder", False), "only the Linear y encoder is implemented"
    for k in ("nan_prob_no_reason", "nan_prob_a_reason", "nan_prob_unknown_reason"):
        assert config.get(k, 0.0) == 0.0, "NanHandlingEncoder is not implemented"


def build_model(config: dict) -> TransformerModel:
    check_config(config)
    return TransformerModel(
        num_features=config["num_features"],
        n_out=config["max_num_classes"],
        ninp=config["emsize"],
        nhead=config["nhead"],
        nhid=config["emsize"] * config["nhid_factor"],
        nlayers=config["nlayers"],
    )


def load_model(path: Path) -> tuple[TransformerModel, dict]:
    """Returns the model in eval mode and the checkpoint config. Downloads the checkpoint if missing."""
    state, _, config = torch.load(download_checkpoint(path), map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    for k in IGNORED_KEYS:
        del state[k]  # KeyError if the checkpoint changed
    model = build_model(config)
    model.load_state_dict(state, strict=True)
    return model.eval(), config
