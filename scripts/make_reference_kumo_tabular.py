"""Write tests/fixtures/kumo_tabular_reference.npz from the original Kumo Tabular code
(structured-data-models at the commit pinned in pyproject.toml's `reference` group).

    uv run python scripts/make_reference_kumo_tabular.py

Upstream runs unmodified through its public API (`KumoTabular(...)(x_context, y_context,
x_query, recipe, num_estimators=1)`), with these runtime additions:
  - the recipe is upstream's default_recipe() minus the random ensemble augmentations
    FlipSign, ShuffleColumns and ShuffleCategories (ensemble member 0, no augmentation);
  - the classifier weights are loaded from weights/kumo_tabular/ (the same file
    `from_pretrained` downloads) instead of the Hugging Face cache;
  - sdm.nn.SDPA.forward is wrapped to record each attention's scaled query, key, value and
    per-head probabilities (computed as softmax(q kᵀ / √d), the math of
    scaled_dot_product_attention without a mask); forward hooks clone module outputs.

Each batch member is a separate upstream call (upstream fits preprocessing per table), so
members may keep different numbers of columns. Keys:
  "<run>__{x_raw (batch, rows, F), y (batch, rows), train_size}" and per member b
  "<run>__m<b>__<name>", in upstream's layouts (no batch axis):
  x (rows, C) preprocessed (C = kept columns), probs (rows - train_size, classes),
  logits (rows - train_size, 10), cells (rows, C, D) cell embedding before the label,
  col_{e} (C, rows, D), induced_{e} (C, M, D), row_{e} (rows, K + C, or K in the last, D),
  row_embedding (rows, K·D), icl_{l} (rows, or rows - train_size in the last layer, D),
  attention <site>_{q,k,v,probs}, heads first: q (..., H, Q, d), k/v (..., H, KV, d),
  probs (..., H, Q, KV); sites col{e}_inducing, col{e}_output, row{e}, icl{l}; q is the scaled query.
To keep the file small (the 128 inducing points dominate), `kept()` drops most per-head tensors:
q/k/v only for layer 0 of the row and ICL attention, none for the column attention (computed from
`induced` and the stream), the column attention maps and induced_{e} only for encoder layer 0.
The residual stream is kept for every layer; the tests check the rest through the hook chain.
"""
import functools
import math
import re

import numpy as np
import torch

import sdm
import sdm.nn
import sdm.processing as sp
from sdm.models.kumo.tabular.model import KumoTabular

from tfm_viz import FIXTURES_DIR
from tfm_viz.data import sample_task
from tfm_viz.exporters.kumo_tabular import CHECKPOINT

from tfm_kumo_tabular.loader import download_checkpoint

# name -> (dataset, rows, train_size, batch, seed)
TASKS = {
    "iris": ("iris", 40, 25, 1, 0),
    "wine": ("wine", 30, 18, 1, 1),
    "wine_nan": ("wine", 24, 15, 2, 3),  # with add_missing()
    "small_train": ("iris", 16, 6, 1, 7),
}
MISSING_TASKS = {"wine_nan"}


def add_missing(x_raw: np.ndarray, train_size: int) -> np.ndarray:
    """NaN and constant patterns that decide DropConstantColumns and the imputation."""
    x = x_raw.copy()
    nan = np.float32("nan")
    x[:train_size, 0, 0] = 5.0  # constant on the train rows: dropped (the circular groups shrink)
    x[:train_size, 0, 1] = 2.0
    x[3, 0, 1] = nan  # constant plus a NaN after the first row: kept (NaN differs)
    x[:train_size, 0, 2] = nan  # only NaNs on the train rows: dropped
    x[0, 1, 4] = nan  # NaN in the first train row: kept, every other value differs from it
    x[:train_size, 1, 4][1:] = 1.0
    x[:, :, 7][np.random.default_rng(5).random(x.shape[:2]) < 0.25] = nan  # scattered NaNs
    x[train_size:, 1, 9] = nan  # NaNs on test rows only
    return x


def recipe() -> sp.Recipe:
    """upstream sdm/models/kumo/tabular/recipe.py without FlipSign, ShuffleColumns, ShuffleCategories."""
    def numerical_processor() -> sp.Sequential:
        return sp.Sequential(
            sp.Cast(torch.float64),
            sp.DropConstantColumns(),
            sp.Standardize(eps=1e-6),
            sp.Clip(-100.0, 100.0),
            sp.Choice(sp.Identity(), sp.PowerTransform(), [sp.RobustScale(), sp.Clip(-3.0, 3.0, method="saturate")],
                      sp.RankGaussian(max_knots=8192), method="round_robin"),
            sp.ClipSigma(threshold=4.0, method="log"),
        )

    return sp.Recipe(
        features=[sp.StypeDispatch(numerical=[numerical_processor()]), sp.SelectColumns(500, method="first"),
                  sp.Cast(torch.float32)],
        target=[sp.StypeDispatch(categorical=[sp.AlignCategories(sort_by="value")])],
        output=sp.TaskDispatch(classification=[sp.AverageEstimators(), sp.Softmax()]),
    )


class Recorder:
    """Per-head attention (wrapped SDPA) and cloned module outputs (forward hooks)."""

    def __init__(self, model: torch.nn.Module):
        self.site: str | None = None
        self.attn: dict[str, dict[str, torch.Tensor]] = {}
        self.out: dict[str, torch.Tensor] = {}
        for name, module in model.named_modules():
            if isinstance(module, sdm.nn.Attention):
                module.register_forward_pre_hook(functools.partial(self._enter, site_name(name)))
        sdpa_forward = sdm.nn.SDPA.forward
        recorder = self

        def recording(sdpa, query, key, value, seqused_key_value=None, attn_mask=None, *, is_causal=False):
            assert seqused_key_value is None and attn_mask is None and not is_causal
            q = query
            if sdpa.query_scaling is not None:
                q = sdpa.query_scaling(query, key_len=key.size(-3))
            q, k, v = (t.transpose(-3, -2) for t in (q, key, value))  # heads first
            q = q.expand(*k.shape[:-3], *q.shape[-3:])  # inducing points: shared over the columns
            probs = (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).softmax(dim=-1)
            assert recorder.site not in recorder.attn, f"{recorder.site}: attention ran twice (chunked?)"
            recorder.attn[recorder.site] = {"q": q, "k": k, "v": v, "probs": probs}
            return sdpa_forward(sdpa, query, key, value, seqused_key_value, attn_mask, is_causal=is_causal)

        sdm.nn.SDPA.forward = recording

    def _enter(self, site: str, _module, _args) -> None:
        self.site = site

    def hook(self, module: torch.nn.Module, key: str) -> None:
        module.register_forward_hook(lambda _m, _a, out: self.out.__setitem__(key, out.detach().clone()))

    def clear(self) -> None:
        self.attn, self.out = {}, {}


def kept(key: str) -> bool:
    """Which recorded tensors go into the fixture (see the module docstring)."""
    m = re.fullmatch(r"(col|row|icl)(\d+)_(\w+)_(q|k|v|probs)|(col|row|icl)(\d+)_(q|k|v|probs)|induced_(\d+)", key)
    if m is None:
        return True  # residual stream, inputs, outputs
    kind, layer, part = (m[1], m[2], m[4]) if m[1] else (m[5], m[6], m[7]) if m[5] else ("induced", m[8], None)
    if kind in ("col", "induced"):
        return layer == "0" and part not in ("q", "k", "v")
    return layer == "0" or part == "probs"


def site_name(module_name: str) -> str:
    """row_embedding.col_blocks.2.inducing_block.attn -> col2_inducing, icl_block.layers.5.attn -> icl5."""
    parts = module_name.split(".")
    if parts[1] == "col_blocks":
        return f"col{parts[2]}_{parts[3].removesuffix('_block')}"
    if parts[1] == "row_blocks":
        return f"row{parts[2]}"
    return f"icl{parts[2]}"


def build_upstream() -> tuple[KumoTabular, torch.nn.Module]:
    model = KumoTabular(task="classification", size="small", pretrained=False, device="cpu")
    inner = model.models["classification"]
    state = torch.load(download_checkpoint(CHECKPOINT), map_location="cpu", weights_only=True)
    inner.load_state_dict(state, strict=True)
    return model.eval(), inner


def main() -> None:
    torch.manual_seed(0)
    model, inner = build_upstream()
    rec = Recorder(inner)
    emb = inner.row_embedding
    rec.hook(emb.cell_embedding, "cells")
    for e, (col, row) in enumerate(zip(emb.col_blocks, emb.row_blocks)):
        rec.hook(col, f"col_{e}")
        rec.hook(col.inducing_block, f"induced_{e}")
        rec.hook(row, f"row_{e}")
    rec.hook(emb, "row_embedding")
    for l, layer in enumerate(inner.icl_block.layers):
        rec.hook(layer, f"icl_{l}")
    rec.hook(inner.icl_block, "logits")
    inputs = {}
    inner.register_forward_pre_hook(lambda _m, args: inputs.update(x=args[0].clone(), y=args[1].clone()))

    fixture = {}
    for run, (dataset, rows, train_size, batch, seed) in TASKS.items():
        x_raw, y = sample_task(dataset, rows, batch, seed)
        if run in MISSING_TASKS:
            x_raw = add_missing(x_raw, train_size)
        x_raw, y = x_raw.transpose(1, 0, 2), y.T  # (batch, rows, ...)
        for b in range(batch):
            classes = np.unique(y[b])
            assert set(np.unique(y[b, :train_size])) == set(classes), f"{run}: a class is missing from train"
            assert np.array_equal(classes, np.arange(len(classes))), f"{run}: labels are not 0..k-1"
            x = torch.from_numpy(x_raw[b])
            labels = torch.from_numpy(y[b]).long()
            rec.clear()
            with torch.no_grad():
                probs = model(x_context=sdm.TableTensor.from_tensor(x[:train_size]),
                              y_context=sdm.TableTensor.from_tensor(labels[:train_size, None]),
                              x_query=sdm.TableTensor.from_tensor(x[train_size:]),
                              recipe=recipe(), num_estimators=1).numerical
            member = {"x": inputs["x"], "probs": probs, **rec.out}
            for site, tensors in rec.attn.items():
                member.update({f"{site}_{k}": v for k, v in tensors.items()})
            fixture.update({f"{run}__m{b}__{k}": v.numpy() for k, v in member.items() if kept(k)})
        fixture[f"{run}__x_raw"] = x_raw
        fixture[f"{run}__y"] = y
        fixture[f"{run}__train_size"] = np.int64(train_size)

    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIXTURES_DIR / "kumo_tabular_reference.npz"
    np.savez_compressed(path, runs=np.array(list(TASKS)), **fixture)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB), runs: {', '.join(TASKS)}")


if __name__ == "__main__":
    main()
