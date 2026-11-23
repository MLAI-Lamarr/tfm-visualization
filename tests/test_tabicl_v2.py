"""Parity tests for the trimmed TabICLv2 (classifier and regressor) against
tests/fixtures/tabicl_v2_{classifier,regressor}_reference.npz, which scripts/make_reference_tabicl_v2.py
writes from the upstream code (tabicl, pinned in pyproject.toml's `reference` group)."""
import numpy as np
import pytest
import torch

from tfm_tabicl_v2 import Preprocessor, TargetScaler, load_model, preprocess, scale_target
from tfm_tabicl_v2.loader import CHECKPOINTS as FILES, IGNORED_KEYS, download_checkpoint, load_checkpoint, sha256_file

from tfm_viz import FIXTURES_DIR
from tfm_viz.exporters.tabicl_v2 import CHECKPOINTS

ATOL = 1e-4  # logits, quantiles (scaled units), probabilities, attention maps
# The pre-norm residual stream grows (|x| up to ~30) and float32 rounding differs between the hand-written
# attention and upstream's scaled_dot_product_attention, so stream tensors get a scale-aware tolerance.
STREAM_ATOL, STREAM_RTOL = 1e-4, 1e-5
VARIANTS = ("classifier", "regressor")
REFERENCE = {v: np.load(FIXTURES_DIR / f"tabicl_v2_{v}_reference.npz") for v in VARIANTS}
RUNS = [(v, str(run)) for v in VARIANTS for run in REFERENCE[v]["runs"]]
MEMBERS = [(v, run, b) for v, run in RUNS for b in range(REFERENCE[v][f"{run}__x_raw"].shape[0])]
COL_BLOCKS, ROW_BLOCKS, ICL_LAYERS, NUM_CLS = 3, 3, 12, 4


def ref(variant: str, run: str, key: str, member: int | None = None) -> np.ndarray:
    return REFERENCE[variant][f"{run}__{key}" if member is None else f"{run}__m{member}__{key}"]


def train_size(variant: str, run: str) -> int:
    return int(ref(variant, run, "train_size"))


@pytest.fixture(scope="module")
def models() -> dict[str, torch.nn.Module]:
    return {v: load_model(CHECKPOINTS[v], v) for v in VARIANTS}


def capture(model) -> tuple[dict[str, torch.Tensor], list]:
    """Forward hooks on every hook point (nn.Identity), keyed by module name."""
    captured, handles = {}, []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Identity) and name:
            handles.append(module.register_forward_hook(
                lambda _m, _a, out, name=name: captured.__setitem__(name, out.detach())))
    return captured, handles


@pytest.fixture(scope="module")
def hooks(models) -> dict[tuple[str, str, int], dict[str, np.ndarray]]:
    """Every hook point of the trimmed model run on upstream's model input, per member."""
    results = {}
    for v, run, b in MEMBERS:
        t = train_size(v, run)
        captured, handles = capture(models[v])
        x = torch.from_numpy(ref(v, run, "x", b))[None]
        y = torch.zeros(1, x.shape[1])
        y[0, :t] = torch.from_numpy(ref(v, run, "y_model", b))
        with torch.no_grad():
            models[v](x, y, torch.tensor(t))
        for h in handles:
            h.remove()
        results[v, run, b] = {k: v_[0].numpy() for k, v_ in captured.items()}
    return results


def close(actual, expected, atol=ATOL):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def close_stream(actual, expected):
    """1e-4 + 1e-5 · max|expected|, like the ONNX-vs-torch tolerance."""
    close(actual, expected, atol=STREAM_ATOL + STREAM_RTOL * float(np.abs(expected).max()))


# --- checkpoints --------------------------------------------------------------------------------

@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoint_is_the_released_file(variant):
    assert sha256_file(CHECKPOINTS[variant]) == FILES[variant][1]


def test_download_rejects_a_wrong_file(tmp_path):
    source = tmp_path / "source.ckpt"
    source.write_bytes(b"not the checkpoint")
    target = tmp_path / "weights" / "model.ckpt"
    with pytest.raises(RuntimeError, match="sha256"):
        download_checkpoint(target, source.as_uri(), FILES["classifier"][1])
    assert not target.exists() and not target.with_suffix(".ckpt.part").exists()
    assert download_checkpoint(target, source.as_uri(), sha256_file(source)).read_bytes() == b"not the checkpoint"


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoint_loads_strict(models, variant):
    state = load_checkpoint(CHECKPOINTS[variant], variant)["state_dict"]
    assert set(models[variant].state_dict()) == set(state) - IGNORED_KEYS[variant]


def test_regressor_has_bias_free_norms(models):
    assert models["classifier"].icl_predictor.ln.bias is not None
    assert models["regressor"].icl_predictor.ln.bias is None


# --- preprocessing ------------------------------------------------------------------------------

@pytest.mark.parametrize("variant,run,b", MEMBERS)
def test_preprocess_reference(variant, run, b):
    x = preprocess(torch.from_numpy(ref(variant, run, "x_raw")[b]), train_size(variant, run))
    # both in float64, cast to float32 at the end: summation order (numpy vs torch) can flip the last bit
    close(x.numpy(), ref(variant, run, "x", b), atol=2e-6)


@pytest.mark.parametrize("variant,run", RUNS)
def test_preprocessor_module(variant, run):
    """The graph version (float32, whole batch, columns compacted) against upstream (float64)."""
    with torch.no_grad():
        x, num_columns = Preprocessor()(torch.from_numpy(ref(variant, run, "x_raw")),
                                        torch.tensor(train_size(variant, run)))
    for b in range(x.shape[0]):
        expected = ref(variant, run, "x", b)
        assert int(num_columns[b]) == expected.shape[1]
        close(x[b, :, :expected.shape[1]].numpy(), expected, atol=1e-5)
        assert (x[b, :, expected.shape[1]:] == 0).all()


@pytest.mark.parametrize("run", ["wine_nan", "diabetes_nan"])
def test_missing_values_drop_columns(run):
    """add_missing(): member 0 drops three columns (constant; constant after imputing a NaN; all NaN on
    the train rows, imputed with 0), member 1 one (constant after imputing its NaN)."""
    variant = "classifier" if run == "wine_nan" else "regressor"
    features = ref(variant, run, "x_raw").shape[2]
    assert ref(variant, run, "x", 0).shape[1] == features - 3
    assert ref(variant, run, "x", 1).shape[1] == features - 1


@pytest.mark.parametrize("run", [run for v, run in RUNS if v == "regressor"])
def test_target_scaling(run):
    """sklearn StandardScaler on the train targets, reference and graph module."""
    y, t = ref("regressor", run, "y"), train_size("regressor", run)
    with torch.no_grad():
        scaled, mean, scale = TargetScaler()(torch.from_numpy(y), torch.tensor(t))
    for b in range(y.shape[0]):
        ys, m, s = scale_target(torch.from_numpy(y[b]), t)
        close(ys[:t].numpy(), ref("regressor", run, "y_model", b), atol=1e-6)
        close(m, ref("regressor", run, "y_mean", b), atol=1e-4)
        close(s, ref("regressor", run, "y_scale", b), atol=1e-4)
        close(scaled[b, :t].numpy(), ref("regressor", run, "y_model", b), atol=1e-5)
        close(float(mean[b, 0]), m, atol=1e-3)  # float32 over targets ~150
        close(float(scale[b, 0]), s, atol=1e-3)


# --- model on upstream's model input ------------------------------------------------------------

@pytest.mark.parametrize("variant,run,b", MEMBERS)
def test_output(hooks, variant, run, b):
    """Logits / raw quantiles (scaled target units) of every row."""
    close(hooks[variant, run, b]["icl_predictor.output"], ref(variant, run, "decoder", b))


@pytest.mark.parametrize("variant,run,b", MEMBERS)
def test_column_embedding(hooks, variant, run, b):
    h = hooks[variant, run, b]
    close_stream(h["col_embedder.cells"].transpose(1, 0, 2), ref(variant, run, "cells", b))
    for i in range(COL_BLOCKS):
        close_stream(h[f"col_embedder.tf_col.blocks.{i}.output"], ref(variant, run, f"col_{i}", b))


@pytest.mark.parametrize("variant,run,b", MEMBERS)
def test_row_interaction(hooks, variant, run, b):
    h = hooks[variant, run, b]
    for i in range(ROW_BLOCKS):
        close_stream(h[f"row_interactor.tf_row.blocks.{i}.output"], ref(variant, run, f"row_{i}", b))
    close_stream(h["row_interactor.output"], ref(variant, run, "row_embedding", b))


@pytest.mark.parametrize("variant,run,b", MEMBERS)
def test_icl_layers(hooks, variant, run, b):
    h = hooks[variant, run, b]
    for l in range(ICL_LAYERS):
        close_stream(h[f"icl_predictor.tf_icl.blocks.{l}.output"], ref(variant, run, f"icl_{l}", b))


@pytest.mark.parametrize("variant,run,b", MEMBERS)
def test_attention_maps(hooks, variant, run, b):
    h, t = hooks[variant, run, b], train_size(variant, run)
    for l in range(ICL_LAYERS):
        probs = h[f"icl_predictor.tf_icl.blocks.{l}.attn.probs"]  # (H, rows, rows)
        close(probs[:, :, :t], ref(variant, run, f"icl{l}_probs", b)[0])
        assert (probs[:, :, t:] == 0).all()
    for i in range(ROW_BLOCKS):
        close(h[f"row_interactor.tf_row.blocks.{i}.attn.probs"], ref(variant, run, f"row{i}_probs", b)[0])
    inducing = h["col_embedder.tf_col.blocks.0.multihead_attn1.attn.probs"]  # (C, H, M, rows)
    close(inducing[..., :t], ref(variant, run, "col0_inducing_probs", b))
    assert (inducing[..., t:] == 0).all()


@pytest.mark.parametrize("variant,run,b", MEMBERS)
def test_query_key_value(hooks, variant, run, b):
    """Layer 0: the query (after QASSMax / RoPE), key and value that enter attention."""
    h, t = hooks[variant, run, b], train_size(variant, run)
    a = "icl_predictor.tf_icl.blocks.0.attn"
    close(h[f"{a}.q"], ref(variant, run, "icl0_q", b)[0])
    close(h[f"{a}.k"][:, :t], ref(variant, run, "icl0_k", b)[0])
    close(h[f"{a}.v"][:, :t], ref(variant, run, "icl0_v", b)[0])
    for part in "qkv":
        close(h[f"row_interactor.tf_row.blocks.0.attn.{part}"], ref(variant, run, f"row0_{part}", b)[0])


# --- hook chain ---------------------------------------------------------------------------------

@pytest.mark.parametrize("variant", VARIANTS)
def test_hook_chain(hooks, variant):
    run = "wine" if variant == "classifier" else "diabetes"
    h = hooks[variant, run, 0]
    for prefix in ("icl_predictor.tf_icl.blocks.3", "row_interactor.tf_row.blocks.1",
                   "col_embedder.tf_col.blocks.2.multihead_attn1", "col_embedder.tf_col.blocks.1.multihead_attn2"):
        a = f"{prefix}.attn"
        close(h[f"{a}.context"], h[f"{a}.probs"] @ h[f"{a}.v"], atol=1e-5)
        close(h[f"{prefix}.attn_residual"], h[f"{prefix}.input"] + h[f"{a}.out"], atol=1e-5)
        close(h[f"{prefix}.output"], h[f"{prefix}.attn_residual"] + h[f"{prefix}.mlp_out"], atol=1e-5)
        close(h[f"{a}.probs"].sum(-1), 1.0, atol=1e-5)
    for a in ("icl_predictor.tf_icl.blocks.3.attn", "col_embedder.tf_col.blocks.0.multihead_attn1.attn"):  # QASSMax
        close(h[f"{a}.q"], h[f"{a}.q_proj"] * h[f"{a}.q_base"] * h[f"{a}.q_mod"], atol=1e-5)
    a = "row_interactor.tf_row.blocks.1.attn"  # RoPE rotates pairs (i, i + d/2): their norms stay
    half = h[f"{a}.q"].shape[-1] // 2
    pair_norm = lambda t: np.hypot(t[..., :half], t[..., half:])  # noqa: E731
    close(pair_norm(h[f"{a}.q"]), pair_norm(h[f"{a}.q_proj"]), atol=1e-5)
    close(pair_norm(h[f"{a}.k"]), pair_norm(h[f"{a}.k_proj"]), atol=1e-5)
    close(h["icl_predictor.tf_icl.blocks.0.input"], h["icl_predictor.input"])
    for l in range(1, ICL_LAYERS):
        close(h[f"icl_predictor.tf_icl.blocks.{l}.input"], h[f"icl_predictor.tf_icl.blocks.{l - 1}.output"])
    for i in range(1, COL_BLOCKS):
        close(h[f"col_embedder.tf_col.blocks.{i}.input"], h[f"col_embedder.tf_col.blocks.{i - 1}.output"])
    k = h["row_interactor.tokens"].shape[1] - NUM_CLS
    close(h["row_interactor.tokens"][:, NUM_CLS:], h["col_embedder.output"][:, :k])


# --- whole pipeline from raw features -----------------------------------------------------------

def pipeline(model, variant: str, x_raw: np.ndarray, y: np.ndarray, t: int) -> np.ndarray:
    """Raw (batch, rows, F) -> class probabilities (batch, rows, classes) at upstream's temperature 0.9,
    or sorted quantiles in target units (batch, rows, 999)."""
    with torch.no_grad():
        x, num_columns = Preprocessor()(torch.from_numpy(x_raw), torch.tensor(t))
        if variant == "classifier":
            out = model(x, torch.from_numpy(y), torch.tensor(t), num_columns)
            return (out[..., :int(y.max()) + 1] / 0.9).softmax(-1).numpy()
        scaled, mean, scale = TargetScaler()(torch.from_numpy(y), torch.tensor(t))
        out = model(x, scaled, torch.tensor(t), num_columns)
        return (out.sort(dim=-1).values * scale[..., None] + mean[..., None]).numpy()


@pytest.mark.parametrize("variant,run", RUNS)
def test_from_raw(models, variant, run):
    """Preprocessor + model on the whole batch at once (members with different kept columns are padded
    and masked) against upstream's predict_proba / predict (mean, median, 10-90% interval)."""
    t = train_size(variant, run)
    out = pipeline(models[variant], variant, ref(variant, run, "x_raw"), ref(variant, run, "y"), t)
    for b in range(out.shape[0]):
        g = lambda key: ref(variant, run, key, b)  # noqa: E731
        if variant == "classifier":
            close(out[b, t:], g("probs"))
            continue
        q, unit = out[b, t:], float(g("y_scale"))  # quantiles in target units (scale ~70): 1e-4 per scaled unit
        close(q, g("quantiles"), atol=ATOL * unit)
        close(q.mean(-1), g("mean"), atol=ATOL * unit)
        close(q[:, 499], g("median"), atol=ATOL * unit)  # α = 0.5 is quantile 500 of 999
        close(q[:, [99, 899]], g("interval"), atol=ATOL * unit)  # α = 0.1, 0.9


@pytest.mark.parametrize("variant", VARIANTS)
def test_test_rows_are_independent(models, variant):
    run = "iris" if variant == "classifier" else "diabetes"
    x, y, t = ref(variant, run, "x_raw"), ref(variant, run, "y"), train_size(variant, run)
    out = pipeline(models[variant], variant, x, y, t)
    shuffled = x.copy()
    shuffled[0, t + 1:] = x[0, t + 1:][::-1] * 1.7  # change every other test row
    close(pipeline(models[variant], variant, shuffled, y, t)[0, t], out[0, t], atol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_dropped_column_changes_nothing(models, variant):
    """A constant column is dropped by preprocessing, so the predictions stay the same."""
    run = "wine" if variant == "classifier" else "diabetes"
    x, y, t = ref(variant, run, "x_raw"), ref(variant, run, "y"), train_size(variant, run)
    padded = np.concatenate([x[:, :, :5], np.full(x.shape[:2] + (1,), 3.0, np.float32), x[:, :, 5:]], axis=-1)
    padded[:, t:, 5] = 9.0  # test values differ, the train rows decide
    atol = 1e-5 if variant == "classifier" else 1e-3  # target units
    close(pipeline(models[variant], variant, padded, y, t), pipeline(models[variant], variant, x, y, t), atol=atol)
