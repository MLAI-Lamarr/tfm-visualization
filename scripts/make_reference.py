"""Write tests/fixtures/tabpfn_v1_reference.npz from the original TabPFN v1 code in
../is_one_layer_enough (the paper's copy of automl/TabPFN, tabpfn_v1 branch).

    uv run python scripts/make_reference.py [--paper-repo ../is_one_layer_enough]

The paper code runs unmodified, with three runtime patches:
  - tabpfn_v1/__init__.py is skipped (it pulls in TabPFNClassifier and sklearn-era imports);
  - `Optional` is put back on torch.nn.modules.transformer, which layer.py imports it from;
  - nn.MultiheadAttention.forward is wrapped to record per-head attention maps (the
    caller still gets the head-averaged maps it expects).
The model is built like load_model_only_inference does, and inputs are preprocessed with
the paper's utils in the order of preprocess_input ('none' transform).

Per run, keys are "<run>__<name>":
  x_raw (rows, batch, F), y (rows, batch), train_size, x (rows, batch, 100), layer_weights (12, 4),
  embedding (rows, batch, 512), final_logits (rows - train_size, batch, 10),
  layer_outputs (12, rows, batch, 512), attn (12, batch, heads, rows, train_size),
  probe_logits (12, rows, batch, 10)
"""
import argparse
import copy
import sys
import types
import typing
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tfm_tabpfn_v1.loader import download_checkpoint

from tfm_viz import FIXTURES_DIR
from tfm_viz.data import sample_task
from tfm_viz.exporters.tabpfn_v1 import CHECKPOINT, NUM_LAYERS, probe_path

# name -> (dataset, rows, train_size, batch, seed)
TASKS = {
    "iris": ("iris", 40, 25, 1, 0),
    "cancer": ("breast_cancer", 48, 32, 2, 1),
    "wine": ("wine", 24, 10, 1, 2),
    "wine_nan": ("wine", 24, 10, 2, 5),  # with add_missing()
}
MISSING_TASKS = {"wine_nan"}


def add_missing(x_raw: np.ndarray, train_size: int) -> np.ndarray:
    """NaN patterns that decide the feature selection: torch.unique counts every NaN as a value
    of its own, so a feature is kept unless its train rows hold at most one unique value."""
    x = x_raw.copy()
    nan = np.float32("nan")
    # member 0
    x[:train_size, 0, 0] = 5.0
    x[3, 0, 0] = nan  # constant plus one NaN on the train rows: kept
    x[:train_size, 0, 1] = nan  # only NaNs on the train rows: kept (every row becomes NaN)
    x[:train_size, 0, 2] = 1.5  # constant, no NaN: dropped
    x[:train_size, 0, 4] = nan
    x[2, 0, 4] = 0.7  # one value plus NaNs: kept
    # member 1
    x[:train_size, 1, 3] = 2.0
    x[train_size + 1, 1, 3] = nan  # constant on the train rows, NaN only in a test row: dropped
    x[:train_size, 1, 6] = nan
    x[train_size:, 1, 6] = 1.0  # one NaN per train row, values only in test rows: kept
    # both: scattered NaNs in train and test rows
    x[:, :, 8][np.random.default_rng(5).random(x.shape[:2]) < 0.25] = nan
    return x


def weighted_runs() -> dict[str, tuple[str, np.ndarray]]:
    """name -> (task, layer_weights) for runs with non-default task_info."""
    attn_query_off = np.ones((NUM_LAYERS, 4), np.float32)
    attn_query_off[3, 1] = 0.0
    ffn_support_half = np.ones((NUM_LAYERS, 4), np.float32)
    ffn_support_half[7, 2] = 0.5
    random = np.random.default_rng(3).uniform(0.0, 1.5, (NUM_LAYERS, 4)).astype(np.float32)
    return {
        "iris_w_attn_query_l3": ("iris", attn_query_off),
        "iris_w_ffn_support_l7": ("iris", ffn_support_half),
        "wine_w_random": ("wine", random),
    }


def import_paper(paper_repo: Path):
    pkg_dir = paper_repo / "FoundationModels" / "TabPFN_v1" / "tabpfn_v1"
    pkg = types.ModuleType("tabpfn_v1")
    pkg.__path__ = [str(pkg_dir)]
    sys.modules["tabpfn_v1"] = pkg
    import torch.nn.modules.transformer as tt

    tt.Optional = typing.Optional
    from tabpfn_v1 import encoders, transformer, utils

    return encoders, transformer, utils


def record_attention() -> None:
    forward = nn.MultiheadAttention.forward

    def recording_forward(self, *args, **kwargs):
        kwargs["average_attn_weights"] = False
        out, weights = forward(self, *args, **kwargs)
        self.recorded.append(weights.detach())
        return out, weights.mean(dim=1)  # the paper code expects head-averaged maps

    nn.MultiheadAttention.forward = recording_forward


def build_paper_model(encoders, transformer):
    """load_model_only_inference, minus the device handling and criterion."""
    state, _, c = torch.load(download_checkpoint(CHECKPOINT), map_location="cpu", weights_only=True)
    model = transformer.TransformerModel(
        encoders.Linear(c["num_features"], c["emsize"], replace_nan_by_zero=True),
        c["max_num_classes"], c["emsize"], c["nhead"], c["emsize"] * c["nhid_factor"], c["nlayers"],
        y_encoder=encoders.Linear(1, c["emsize"]), dropout=c["dropout"],
        efficient_eval_masking=c["efficient_eval_masking"],
    )
    model.criterion = nn.CrossEntropyLoss(reduction="none", weight=torch.ones(int(c["max_num_classes"])))
    model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    return model.eval()


def paper_preprocess(utils, x_raw: np.ndarray, train_size: int, max_features: int = 100) -> torch.Tensor:
    """preprocess_input with preprocess_transform='none', normalize_with_test=False."""
    members = []
    for b in range(x_raw.shape[1]):
        x = torch.from_numpy(x_raw[:, b:b + 1])
        x = utils.normalize_data(x, normalize_positions=train_size)
        x = x[:, 0, :]
        sel = [len(torch.unique(x[0:train_size, col])) > 1 for col in range(x.shape[1])]
        x = x[:, sel].unsqueeze(1)
        x = utils.remove_outliers(x, normalize_positions=train_size)
        x = utils.normalize_by_used_features_f(x, x.shape[-1], max_features, normalize_with_sqrt=False)
        members.append(torch.cat([x, torch.zeros(x.shape[0], 1, max_features - x.shape[-1])], -1))
    return torch.cat(members, dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-repo", type=Path, default=Path(__file__).resolve().parents[2] / "is_one_layer_enough")
    args = parser.parse_args()

    encoders, transformer, utils = import_paper(args.paper_repo)
    record_attention()
    model = build_paper_model(encoders, transformer)
    probes = []
    for l in range(NUM_LAYERS):
        probe = copy.deepcopy(model.decoder)
        probe.load_state_dict(torch.load(probe_path(l), map_location="cpu"))
        probes.append(probe.eval())

    inputs = {}
    for name, (dataset, rows, train_size, batch, seed) in TASKS.items():
        x_raw, y = sample_task(dataset, rows, batch, seed)
        if name in MISSING_TASKS:
            x_raw = add_missing(x_raw, train_size)
        inputs[name] = (x_raw, y, train_size, paper_preprocess(utils, x_raw, train_size))

    runs = {name: (name, np.ones((NUM_LAYERS, 4), np.float32)) for name in TASKS}
    runs.update(weighted_runs())

    fixture = {}
    for run, (task, w) in runs.items():
        x_raw, y, train_size, x = inputs[task]
        layers_info = [
            (l, {"w_attn_on_support": float(w[l, 0]), "w_attn_on_query": float(w[l, 1]),
                 "w_ffn_on_support": float(w[l, 2]), "w_ffn_on_query": float(w[l, 3])})
            for l in range(NUM_LAYERS)
        ]
        layers = model.transformer_encoder.layers
        for layer in layers:
            layer.self_attn.recorded = []
        with torch.no_grad():
            final = model((x, torch.from_numpy(y)), src_mask=train_size, single_eval_pos=train_size,
                          layers_info=layers_info)
            outputs = [layer.embeddings for layer in layers]
            probe_logits = [p(o) for p, o in zip(probes, outputs)]
        # Each layer calls attention twice: train rows (queries) then test rows, both on train keys.
        attn = [torch.cat(layer.self_attn.recorded, dim=2) for layer in layers]

        result = {
            "x_raw": x_raw, "y": y, "train_size": np.int64(train_size), "x": x, "layer_weights": w,
            "embedding": layers[0].in_embeddings, "final_logits": final,
            "layer_outputs": torch.stack(outputs), "attn": torch.stack(attn),
            "probe_logits": torch.stack(probe_logits),
        }
        for k, v in result.items():
            fixture[f"{run}__{k}"] = v.numpy() if isinstance(v, torch.Tensor) else v

    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIXTURES_DIR / "tabpfn_v1_reference.npz"
    np.savez_compressed(path, runs=np.array(list(runs)), **fixture)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB), runs: {', '.join(runs)}")


if __name__ == "__main__":
    main()
