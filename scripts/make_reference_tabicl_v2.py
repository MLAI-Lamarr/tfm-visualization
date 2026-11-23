"""Write tests/fixtures/tabicl_v2_{classifier,regressor}_reference.npz from the upstream TabICLv2 code
(tabicl==2.2.0, pinned in pyproject.toml's `reference` group).

    uv run python scripts/make_reference_tabicl_v2.py

Upstream runs unmodified through its scikit-learn API (TabICLClassifier.fit/predict_proba,
TabICLRegressor.fit/predict) with these runtime choices and additions:
  - one ensemble member without augmentation: n_estimators=1, norm_methods=["none"],
    feat_shuffle_method="none", class_shuffle_method="none"; CPU, no AMP, no flash attention;
  - the checkpoints are loaded from weights/tabicl_v2/ (model_path; the same files upstream downloads);
  - tabicl._model.attention.sdpa_with_flattened_batch is wrapped to record each attention's query
    (after RoPE and QASSMax, the q that enters q kᵀ), key, value and per-head probabilities
    softmax(q kᵀ / √d) (no mask: upstream slices the keys); forward hooks clone module outputs
    (upstream adds the label embeddings in place).

Each batch member is a separate upstream call (upstream fits preprocessing per table), so members may
keep different numbers of columns. Keys:
  "<run>__{x_raw (batch, rows, F), y (batch, rows), train_size}" and per member b "<run>__m<b>__<name>",
  in upstream's layouts (no batch axis; C = kept columns; the 4 CLS placeholder columns of the column
  embedding are dropped):
  x (rows, C) model input, y_model (train_size,) the labels / scaled targets the model got,
  cells (C, rows, E) the column transformer's input (projection + label), col_{b} (C, rows, E), row_{b} (rows, 4 + C, or 4 in the last, E), row_embedding (rows, 512),
  icl_{l} (rows, 512), decoder (rows, 10 | 999) for every row;
  attention <site>_{q,k,v,probs}, heads first: q (..., H, Q, d), k/v (..., H, KV, d), probs (..., H, Q, KV);
  sites col{b}_inducing, col{b}_output, row{b}, icl{l}; column sites with the CLS columns dropped
  (upstream adds the label embedding to their -100 placeholders in place, so they are not skipped and
  run through the column transformer; their output is overwritten by the CLS tokens).
  classifier: probs (test rows, classes) from predict_proba;
  regressor: mean, median (test rows,), interval (test rows, 2) at α = 0.1, 0.9 and quantiles
  (test rows, 999), all from predict() in target units; y_mean, y_scale (upstream's y_scaler_).
To keep the files small, `kept()` stores q/k/v only for layer 0 of the row and ICL attention, the
column attention only as block 0's inducing-step probs; the residual stream for every layer. The tests check the rest through the hook chain.
"""
import functools
import math
import re

import numpy as np
import torch

import tabicl._model.attention as upstream_attention
from tabicl import TabICLClassifier, TabICLRegressor
from tabicl._model.layers import MultiheadAttention

from tfm_viz import FIXTURES_DIR
from tfm_viz.data import sample_task
from tfm_viz.exporters.tabicl_v2 import CHECKPOINTS

from tfm_tabicl_v2.loader import CHECKPOINTS as FILES, download_checkpoint, checkpoint_url

NUM_CLS = 4
# variant -> name -> (dataset, rows, train_size, batch, seed)
TASKS = {
    "classifier": {
        "iris": ("iris", 40, 25, 1, 0),
        "wine": ("wine", 30, 18, 1, 1),
        "wine_nan": ("wine", 24, 15, 2, 3),  # with add_missing()
        "small_train": ("iris", 16, 6, 1, 7),
    },
    "regressor": {
        "diabetes": ("diabetes", 40, 28, 1, 0),
        "diabetes_nan": ("diabetes", 30, 20, 2, 3),  # with add_missing()
        "small_train": ("diabetes", 16, 8, 1, 7),
    },
}
MISSING_TASKS = {"wine_nan", "diabetes_nan"}


def add_missing(x_raw: np.ndarray, train_size: int) -> np.ndarray:
    """NaN and constant patterns that decide the imputation and UniqueFeatureFilter (on imputed values)."""
    x = x_raw.copy()
    nan = np.float32("nan")
    x[:train_size, 0, 0] = 5.0  # constant on the train rows: dropped (the circular groups shrink)
    x[:train_size, 0, 1] = 2.0
    x[3, 0, 1] = nan  # constant plus a NaN: imputed with the constant, so dropped too
    x[:train_size, 0, 2] = nan  # only NaNs on the train rows: imputed with 0, dropped
    x[0, 1, 4] = nan  # NaN in the first train row: imputed with the mean of the others, kept
    x[:train_size, 1, 4][1:] = 1.0  # ... which are constant: the column is 1.0 throughout, dropped
    x[:, :, 7][np.random.default_rng(5).random(x.shape[:2]) < 0.25] = nan  # scattered NaNs
    x[train_size:, 1, 9] = nan  # NaNs on test rows only
    return x


class Recorder:
    """Per-head attention (wrapped SDPA) and cloned module outputs (forward hooks)."""

    def __init__(self):
        self.site: str | None = None
        self.attn: dict[str, dict[str, torch.Tensor]] = {}
        self.out: dict[str, torch.Tensor] = {}
        sdpa = upstream_attention.sdpa_with_flattened_batch
        recorder = self

        def recording(q, k, v, attn_mask=None, dropout_p=0.0, ssmax_layer=None):
            assert attn_mask is None and dropout_p == 0.0
            q_scaled = q
            if ssmax_layer is not None:
                flat = q.reshape(-1, *q.shape[-3:])
                q_scaled = ssmax_layer(flat, k.size(-2)).view(q.shape)
            probs = (q_scaled @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).softmax(dim=-1)
            assert recorder.site not in recorder.attn, f"{recorder.site}: attention ran twice (batched?)"
            tensors = {"q": q_scaled, "k": k, "v": v, "probs": probs}
            if recorder.site.startswith("col"):  # (1, C + 4, H, ...): drop the CLS placeholder columns
                tensors = {n: t[0, NUM_CLS:] for n, t in tensors.items()}
            recorder.attn[recorder.site] = {n: t.clone() for n, t in tensors.items()}
            return sdpa(q, k, v, attn_mask, dropout_p, ssmax_layer)

        upstream_attention.sdpa_with_flattened_batch = recording

    def attach(self, model: torch.nn.Module) -> None:
        for name, module in model.named_modules():
            if isinstance(module, MultiheadAttention):
                module.register_forward_pre_hook(functools.partial(self._enter, site_name(name)))
        col, row, icl = model.col_embedder, model.row_interactor, model.icl_predictor
        col.register_forward_pre_hook(self._inputs, with_kwargs=True)
        col.tf_col.blocks[0].register_forward_pre_hook(
            lambda _m, args: self.out.__setitem__("cells", args[0][0, NUM_CLS:].clone()))
        for b, block in enumerate(col.tf_col.blocks):
            self.hook(block, f"col_{b}", lambda t: t[0, NUM_CLS:])
        for b, block in enumerate(row.tf_row.blocks):
            self.hook(block, f"row_{b}", lambda t: t[0])
        self.hook(row, "row_embedding", lambda t: t[0])
        for l, block in enumerate(icl.tf_icl.blocks):
            self.hook(block, f"icl_{l}", lambda t: t[0])
        self.hook(icl.decoder, "decoder", lambda t: t[0])

    def _enter(self, site: str, _module, _args) -> None:
        self.site = site

    def _inputs(self, _module, args, kwargs) -> None:
        self.out["x"] = args[0][0].clone()
        self.out["y_model"] = kwargs["y_train"][0].clone()

    def hook(self, module: torch.nn.Module, key: str, select) -> None:
        module.register_forward_hook(lambda _m, _a, out: self.out.__setitem__(key, select(out).detach().clone()))

    def clear(self) -> None:
        self.attn, self.out = {}, {}


def site_name(module_name: str) -> str:
    """col_embedder.tf_col.blocks.2.multihead_attn1.attn -> col2_inducing, ...multihead_attn2.attn -> col2_output,
    row_interactor.tf_row.blocks.1.attn -> row1, icl_predictor.tf_icl.blocks.5.attn -> icl5."""
    parts = module_name.split(".")
    if parts[1] == "tf_col":
        return f"col{parts[3]}_{'inducing' if parts[4] == 'multihead_attn1' else 'output'}"
    return f"{'row' if parts[1] == 'tf_row' else 'icl'}{parts[3]}"


def kept(key: str) -> bool:
    """Which recorded tensors go into the fixture (see the module docstring)."""
    m = re.fullmatch(r"(col|row|icl)(\d+)(_inducing|_output)?_(q|k|v|probs)", key)
    if m is None:
        return True
    kind, layer, site, part = m[1], m[2], m[3], m[4]
    if kind == "col":
        return layer == "0" and site == "_inducing" and part == "probs"
    return layer == "0" or part == "probs"


def estimator(variant: str):
    path = download_checkpoint(CHECKPOINTS[variant], checkpoint_url(variant), FILES[variant][1])
    common = dict(n_estimators=1, norm_methods=["none"], feat_shuffle_method="none", model_path=str(path),
                  allow_auto_download=False, device="cpu", use_amp=False, use_fa3=False, random_state=0)
    if variant == "classifier":
        return TabICLClassifier(class_shuffle_method="none", **common)
    return TabICLRegressor(**common)


def main() -> None:
    torch.manual_seed(0)
    rec = Recorder()
    for variant, tasks in TASKS.items():
        fixture = {}
        for run, (dataset, rows, train_size, batch, seed) in tasks.items():
            x_raw, y = sample_task(dataset, rows, batch, seed)
            if run in MISSING_TASKS:
                x_raw = add_missing(x_raw, train_size)
            x_raw, y = x_raw.transpose(1, 0, 2), y.T  # (batch, rows, ...)
            for b in range(batch):
                if variant == "classifier":
                    classes = np.unique(y[b])
                    assert set(np.unique(y[b, :train_size])) == set(classes), f"{run}: a class is missing from train"
                    assert np.array_equal(classes, np.arange(len(classes))), f"{run}: labels are not 0..k-1"
                est = estimator(variant)
                x_train, y_train, x_test = x_raw[b, :train_size], y[b, :train_size], x_raw[b, train_size:]
                rec.clear()
                with torch.no_grad():
                    est.fit(x_train, y_train)
                    rec.attach(est.model_)
                    if variant == "classifier":
                        member = {"probs": est.predict_proba(x_test)}
                    else:
                        out = est.predict(x_test, output_type=["mean", "median", "quantiles", "raw_quantiles"],
                                          alphas=[0.1, 0.9])
                        member = {"mean": out["mean"], "median": out["median"], "interval": out["quantiles"],
                                  "quantiles": out["raw_quantiles"], "y_mean": est.y_scaler_.mean_[0],
                                  "y_scale": est.y_scaler_.scale_[0]}
                member = {k: np.asarray(v) for k, v in member.items()}
                member.update({k: v.numpy() for k, v in rec.out.items()})
                for site, tensors in rec.attn.items():
                    member.update({f"{site}_{k}": v.numpy() for k, v in tensors.items()})
                fixture.update({f"{run}__m{b}__{k}": v for k, v in member.items() if kept(k)})
            fixture[f"{run}__x_raw"] = x_raw
            fixture[f"{run}__y"] = y
            fixture[f"{run}__train_size"] = np.int64(train_size)

        FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
        path = FIXTURES_DIR / f"tabicl_v2_{variant}_reference.npz"
        np.savez_compressed(path, runs=np.array(list(tasks)), **fixture)
        print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB), runs: {', '.join(tasks)}")


if __name__ == "__main__":
    main()
