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


# --- the exported graph -------------------------------------------------------------------------

from tfm_viz.exporters import tabicl_v2  # noqa: E402

import onnx_parity  # noqa: E402

VARIANT = {"classifier": tabicl_v2.CLASSIFIER, "regressor": tabicl_v2.REGRESSOR}
# ONNX vs torch: onnxruntime's and torch's float32 kernels drift apart through the pre-norm stream (late
# attention scores ~7 differ by up to 2.2e-4); quantiles in target units are covered by the relative part.
ONNX_ATOL, ONNX_RTOL = tabicl_v2.ONNX_TOLERANCE


@pytest.fixture(scope="module")
def graphs(models):
    return {v: VARIANT[v].graph(models[v]) for v in VARIANTS}


def graph_inputs(variant: str, run: str, y: np.ndarray | None = None) -> dict[str, torch.Tensor]:
    """The graph's (rows, batch, ...) inputs for a fixture run."""
    y = ref(variant, run, "y").T if y is None else y
    inputs = {"x": torch.from_numpy(ref(variant, run, "x_raw").transpose(1, 0, 2).copy()),
              "y": torch.from_numpy(y.astype(np.float32).copy()), "train_size": torch.tensor(train_size(variant, run))}
    if variant == "classifier":
        inputs["num_classes"] = torch.tensor(int(ref(variant, run, "y").max()) + 1)
    return inputs


def run_graph(graph, inputs: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    with torch.no_grad():
        return {k: v.numpy() for k, v in zip(graph.variant.output_names, graph(*inputs.values()))}


@pytest.mark.parametrize("run", [run for v, run in RUNS if v == "classifier"])
def test_classifier_graph_from_raw_features(graphs, run):
    """Upstream's probabilities from raw features; the readout, the logit lens and accuracy."""
    t, out = train_size("classifier", run), run_graph(graphs["classifier"], graph_inputs("classifier", run))
    y, k = ref("classifier", run, "y").T, int(ref("classifier", run, "y").max()) + 1
    for b in range(y.shape[1]):
        close(out["final_probs"][t:, b, :k], ref("classifier", run, "probs", b))
    assert np.all(out["final_probs"][..., k:] == 0)
    for prefix in [f"layer_{l}_probe" for l in range(ICL_LAYERS)] + ["final"]:
        expected = torch.from_numpy(out[f"{prefix}_logits"][..., :k] / 0.9).softmax(-1).numpy()
        close(out[f"{prefix}_probs"][..., :k], expected, atol=1e-6)
        np.testing.assert_array_equal(out[f"{prefix}_pred"], expected.argmax(-1))
        close(out[f"{prefix}_accuracy"], (expected[t:].argmax(-1) == y[t:]).mean(axis=0), atol=1e-6)
    # the raw logit lens of the last layer is the model's own prediction
    np.testing.assert_array_equal(out[f"layer_{ICL_LAYERS - 1}_probe_logits"], out["final_logits"])


@pytest.mark.parametrize("run", [run for v, run in RUNS if v == "regressor"])
def test_regressor_graph_from_raw_features(graphs, run):
    """Upstream's predict() from raw features (quantiles, mean, median, interval in target units); R² and
    RMSE like sklearn; the logit lens."""
    from sklearn.metrics import r2_score

    t, out = train_size("regressor", run), run_graph(graphs["regressor"], graph_inputs("regressor", run))
    y = ref("regressor", run, "y").T
    for b in range(y.shape[1]):
        g = lambda key: ref("regressor", run, key, b)  # noqa: E731
        unit = float(g("y_scale"))
        close(out["final_quantiles"][t:, b], g("quantiles"), atol=ATOL * unit)
        close(out["final_mean"][t:, b], g("mean"), atol=ATOL * unit)
        close(out["final_median"][t:, b], g("median"), atol=ATOL * unit)
        close(np.stack([out["final_lower"][t:, b], out["final_upper"][t:, b]], -1), g("interval"), atol=ATOL * unit)
    for prefix in [f"layer_{l}_probe" for l in range(ICL_LAYERS)] + ["final"]:
        q = out[f"{prefix}_quantiles"]
        assert (np.diff(q, axis=-1) >= 0).all()
        close(out[f"{prefix}_mean"], q.mean(-1), atol=1e-3)
        for b in range(y.shape[1]):
            pred = out[f"{prefix}_mean"][t:, b]
            close(out[f"{prefix}_r2"][b], r2_score(y[t:, b], pred), atol=1e-4)
            close(out[f"{prefix}_rmse"][b], np.sqrt(np.mean((y[t:, b] - pred) ** 2)), atol=1e-3)
    np.testing.assert_array_equal(out[f"layer_{ICL_LAYERS - 1}_probe_quantiles"], out["final_quantiles"])
    assert out["preprocess_target"].shape == y.shape


@pytest.mark.parametrize("variant", VARIANTS)
def test_graph_ignores_test_labels(graphs, variant):
    run = "iris" if variant == "classifier" else "diabetes"
    inputs = graph_inputs(variant, run)
    t = int(inputs["train_size"])
    out = run_graph(graphs[variant], inputs)
    inputs["y"][t:] = -1 if variant == "classifier" else np.nan
    unknown = run_graph(graphs[variant], inputs)
    main, metric = ("final_logits", "final_accuracy") if variant == "classifier" else ("final_quantiles", "final_r2")
    np.testing.assert_array_equal(unknown[main], out[main])
    assert np.isnan(unknown[metric]).all()
    if variant == "regressor":
        assert np.isnan(unknown["final_rmse"]).all()


@pytest.mark.parametrize("variant", VARIANTS)
def test_graph_test_rows_in_chunks(graphs, variant):
    """The web app's plot runs grid points as test rows in chunks next to the train rows: every prediction
    (final and per lens) is the same as with all test rows at once."""
    run = "wine_nan" if variant == "classifier" else "diabetes_nan"
    inputs = graph_inputs(variant, run)
    t, n = int(inputs["train_size"]), inputs["x"].shape[0]
    whole = run_graph(graphs[variant], inputs)
    middle = t + (n - t) // 2
    suffix = "_probs" if variant == "classifier" else "_mean"
    names = [name for name in graphs[variant].variant.output_names
             if name == f"final{suffix}" or name.endswith(f"_probe{suffix}")]
    for rows in (slice(t, middle), slice(middle, None)):
        keep = torch.cat([torch.arange(t), torch.arange(n)[rows]])
        part = run_graph(graphs[variant], {**inputs, "x": inputs["x"][keep], "y": inputs["y"][keep]})
        for name in names:
            close(part[name][t:], whole[name][rows], atol=1e-5 if variant == "classifier" else 1e-3)


def test_graph_cell_features(graphs):
    """Each cell's original features: groups c+1, c+2, c+4 (circular) over the kept features."""
    out = run_graph(graphs["classifier"], graph_inputs("classifier", "wine_nan"))
    for b in range(2):
        kept = np.flatnonzero(out["preprocess_used_features"][b])
        n = len(kept)
        assert out["preprocess_num_columns"][b] == n == ref("classifier", "wine_nan", "x", b).shape[1]
        expected = np.full((out["embedding_cell_features"].shape[1], 3), -1)
        for c in range(n):
            expected[c] = kept[[(c + s) % n for s in (1, 2, 4)]]
        np.testing.assert_array_equal(out["embedding_cell_features"][b], expected)


@pytest.mark.parametrize("variant", VARIANTS)
def test_graph_hooks_match_model(graphs, hooks, variant):
    """The graph's outputs are the model's hook points, reordered rows first."""
    run = "wine" if variant == "classifier" else "diabetes"
    out = run_graph(graphs[variant], graph_inputs(variant, run))
    h = hooks[variant, run, 0]
    # the graph preprocesses in float32 itself (the hooks ran on upstream's float64 result)
    close_stream(out["columns_2_output"][:, 0], h["col_embedder.tf_col.blocks.2.output"].transpose(1, 0, 2))
    close(out["rows_1_probs"][:, 0], h["row_interactor.tf_row.blocks.1.attn.probs"])
    close(out["columns_0_inducing_probs"][0], h["col_embedder.tf_col.blocks.0.multihead_attn1.attn.probs"])
    close(out["layer_4_attn_q_base"][0], h["icl_predictor.tf_icl.blocks.4.attn.q_base"][:, 0], atol=1e-5)
    close(out["columns_1_inducing_q_base"][0], h["col_embedder.tf_col.blocks.1.multihead_attn1.attn.q_base"][0, :, 0],
          atol=1e-5)
    close_stream(out["layer_7_output"][:, 0], h["icl_predictor.tf_icl.blocks.7.output"])


@pytest.mark.parametrize("variant,run", RUNS)
def test_graph_column_attention_rollout(graphs, variant, run):
    """columns_0_attention = mean_h(rows <- points) @ mean_h(points <- train rows), with upstream's inducing map."""
    t, out = train_size(variant, run), run_graph(graphs[variant], graph_inputs(variant, run))
    rollout = out["columns_0_attention"]  # (B, cells, rows, rows)
    for b in range(rollout.shape[0]):
        inducing = ref(variant, run, "col0_inducing_probs", b)  # (cells, heads, points, train rows)
        cells = inducing.shape[0]
        expected = out["columns_0_probs"][b, :cells].mean(1) @ inducing.mean(1)
        close(rollout[b, :cells, :, :t], expected)
        close(rollout[b, :cells].sum(-1), np.ones(rollout.shape[2:3])[None].repeat(cells, 0), atol=1e-5)
    assert (rollout[..., t:] == 0).all()


@pytest.fixture(scope="module")
def onnx_sessions(tmp_path_factory):
    return {v: onnx_parity.onnx_session(VARIANT[v].build(), tmp_path_factory.mktemp(v)) for v in VARIANTS}


@pytest.mark.parametrize("variant,dataset,rows,train_size,batch,features", [
    ("classifier", "iris", 60, 50, 1, 4), ("classifier", "wine", 45, 20, 2, 12), ("classifier", "breast_cancer", 80, 60, 1, 7),
    ("regressor", "diabetes", 60, 45, 1, 10), ("regressor", "diabetes", 35, 20, 2, 5), ("regressor", "breast_cancer", 70, 50, 1, 12),
])
def test_onnx_matches_torch(onnx_sessions, graphs, variant, dataset, rows, train_size, batch, features):
    inputs = VARIANT[variant].sample_inputs(rows=rows, train_size=train_size, batch=batch, seed=7, dataset=dataset)
    inputs["x"] = inputs["x"][..., :features].contiguous()
    assert_onnx_matches_torch(onnx_sessions[variant], graphs[variant], inputs)


@pytest.mark.parametrize("variant,run", [("classifier", "wine_nan"), ("regressor", "diabetes_nan")])
def test_onnx_matches_torch_with_dropped_columns(onnx_sessions, graphs, variant, run):
    """NaNs and members that keep different numbers of features."""
    inputs = graph_inputs(variant, run)
    assert np.isnan(inputs["x"].numpy()).any()
    assert_onnx_matches_torch(onnx_sessions[variant], graphs[variant], inputs)


def assert_onnx_matches_torch(session, graph, inputs: dict[str, torch.Tensor]) -> None:
    onnx_parity.assert_onnx_matches_torch(session, graph, graph.variant.output_names, inputs, atol=ONNX_ATOL,
                                          rtol=ONNX_RTOL, probs_atol=ATOL)


# --- claims of the paper (arXiv 2602.11139; docs/tabicl_v2_paper_check.md) ------------------------------

@pytest.fixture(scope="module")
def claim_out(graphs) -> dict[str, dict[str, np.ndarray]]:
    """The graph on iris (classifier) and diabetes (regressor)."""
    return {v: run_graph(graphs[v], graph_inputs(v, "iris" if v == "classifier" else "diabetes")) for v in VARIANTS}


@pytest.mark.parametrize("variant", VARIANTS)
def test_claim_sizes(models, variant):
    """Table A.1 and Sec. 7 (the official checkpoint has 8 heads): TFcol 3 ISAB blocks, 128 inducing vectors,
    d = 128, 8 heads; TFrow 3 blocks, d = 128, 8 heads, 4 [CLS]; TFicl 12 layers, d = 512, 8 heads; FFN 2×;
    prediction head a 2-layer MLP with hidden 1024 and 10 logits / 999 quantiles; "around 28M parameters"."""
    m = models[variant]
    col, row, icl = m.col_embedder.tf_col.blocks, m.row_interactor, m.icl_predictor
    assert len(col) == 3 and col[0].ind_vectors.shape == (128, 128)
    assert col[0].multihead_attn1.attn.num_heads == col[0].multihead_attn2.attn.num_heads == 8
    assert len(row.tf_row.blocks) == 3 and row.cls_tokens.shape == (4, 128) and row.tf_row.blocks[0].attn.num_heads == 8
    assert len(icl.tf_icl.blocks) == 12 and icl.tf_icl.blocks[0].attn.num_heads == 8
    for block in (col[0].multihead_attn1, row.tf_row.blocks[0], icl.tf_icl.blocks[0]):
        assert block.linear1.out_features == 2 * block.linear1.in_features
    assert icl.tf_icl.blocks[0].linear1.in_features == 512
    hidden, out = icl.decoder[0], icl.decoder[2]
    assert (hidden.in_features, hidden.out_features) == (512, 1024)
    assert out.out_features == (10 if variant == "classifier" else 999)
    assert 27e6 < sum(p.numel() for p in m.parameters()) < 29e6


def test_claim_feature_groups(models, claim_out):
    """Sec. 3: "the j-th group contains columns at positions (j, j+1, j+3) mod m", each through one shared
    Lin: R³ → R^d. The code numbers the cells from j = c + 1 (cell c = features c+1, c+2, c+4): the same m
    groups, in the paper's member order, shifted by one cell."""
    m = int(claim_out["classifier"]["preprocess_num_columns"][0])
    groups = claim_out["classifier"]["embedding_cell_features"][0, :m]
    paper = {tuple((j + s) % m for s in (0, 1, 3)) for j in range(m)}
    assert {tuple(g) for g in groups} == paper
    np.testing.assert_array_equal(groups[0], [(1 + s) % m for s in (0, 1, 3)])
    assert models["classifier"].col_embedder.in_linear.in_features == 3


def test_claim_no_repeated_pairs_from_seven_columns(models):
    """Sec. 3: "for tables with at least 7 columns, no pair of columns appears together in more than one
    group" (up to the app's 12 features); with 6 columns some pair repeats."""
    embedder = models["classifier"].col_embedder

    def pairs(m: int) -> list[frozenset]:
        index = embedder.index(torch.tensor([m]), torch.zeros(1, 1, m))[0].tolist()
        return [frozenset((a, b)) for group in index for i, a in enumerate(group) for b in group[i + 1:]]

    for m in range(7, 13):
        assert len(set(pairs(m))) == len(pairs(m)) == 3 * m
    assert len(set(pairs(6))) < len(pairs(6))


@pytest.mark.parametrize("variant", VARIANTS)
def test_claim_target_embedding_on_train_rows(claim_out, variant):
    """Sec. 3: "E2[i,j] = E1[i,j] + Embed_TAE(y_i)" for training rows, added "to all features"; Embed_TAE is
    "a linear layer for regression or a learnable lookup table for classification"; the ICL stage adds its
    own target embedding to the training rows' vectors (Sec. A.4)."""
    out = claim_out[variant]
    t = int(train_size(variant, "iris" if variant == "classifier" else "diabetes"))
    cells = out["embedding_cells"] - out["embedding_cell_tokens"]  # (rows, batch, cells, E)
    rows = out["icl_input"] - out["row_embedding"]  # (rows, batch, 512)
    assert np.abs(cells[t:]).max() == 0 and np.abs(rows[t:]).max() == 0
    m = int(out["preprocess_num_columns"][0])
    close(cells[:t, :, :m], np.broadcast_to(cells[:t, :, :1], cells[:t, :, :m].shape), atol=1e-5)  # every feature
    for label in (cells[:t, 0, 0], rows[:t, 0]):
        if variant == "classifier":
            y = ref(variant, "iris", "y")[0, :t].astype(int)
            for k in np.unique(y):  # one vector per class
                close(label[y == k], np.broadcast_to(label[y == k][:1], label[y == k].shape), atol=1e-5)
            assert len(np.unique(y)) == 3 and np.abs(label[y == 0][0] - label[y == 1][0]).max() > 0.1
        else:  # affine in the standardized target: label = ỹ w + b
            y = out["preprocess_target"][:t, 0]
            design = np.stack([y, np.ones_like(y)], -1)
            fit = design @ np.linalg.lstsq(design, label, rcond=None)[0]
            close(fit, label, atol=1e-4)


@pytest.mark.parametrize("variant", VARIANTS)
def test_claim_qassmax(graphs, models, variant):
    """Sec. 3: "q̃ = q · MLP_base(log n) · (1 + tanh(MLP_gate(q)))" with n the size of the training set,
    MLP_base: R → R^(H × d_head) and MLP_gate: R^d_head → R^d_head, two-layer MLPs with 64 hidden neurons;
    the gate is bounded in (0, 2); applied in TFicl and where TFcol's inducing points aggregate the rows,
    not in TFrow and not in the rows-over-points step."""
    model, graph = models[variant], graphs[variant]
    a = run_graph(graph, VARIANT[variant].sample_inputs(rows=60, train_size=50))
    b = run_graph(graph, VARIANT[variant].sample_inputs(rows=60, train_size=20))
    for l in (0, 11):
        ssmax = model.icl_predictor.tf_icl.blocks[l].attn.ssmax_layer
        with torch.no_grad():
            close(a[f"layer_{l}_attn_q_base"][0], ssmax.base(torch.tensor(50))[:, 0].numpy(), atol=1e-6)
            close(b[f"layer_{l}_attn_q_base"][0], ssmax.base(torch.tensor(20))[:, 0].numpy(), atol=1e-6)
        assert np.abs(a[f"layer_{l}_attn_q_base"] - b[f"layer_{l}_attn_q_base"]).max() > 1e-3  # depends on n
        mod = a[f"layer_{l}_attn_q_mod"]
        assert mod.min() > 0 and mod.max() < 2
        close(a[f"layer_{l}_attn_q"], a[f"layer_{l}_attn_q_proj"] * a[f"layer_{l}_attn_q_base"][:, :, None] * mod,
              atol=1e-5 + 1e-6 * float(np.abs(a[f"layer_{l}_attn_q"]).max()))
        assert ssmax.base_mlp[0].out_features == ssmax.query_mlp[0].out_features == 64
        assert ssmax.base_mlp[2].out_features == 8 * 64 and ssmax.query_mlp[2].out_features == 64
    for block in model.col_embedder.tf_col.blocks:
        assert block.multihead_attn1.attn.ssmax_layer is not None
        assert block.multihead_attn2.attn.ssmax_layer is None
    assert all(block.attn.ssmax_layer is None for block in model.row_interactor.tf_row.blocks)
    names = graph.variant.output_names
    assert "columns_0_inducing_q_base" in names and not any(n.startswith("rows_") and "q_base" in n for n in names)


@pytest.mark.parametrize("variant", VARIANTS)
def test_claim_row_interaction(claim_out, models, variant):
    """App. A.2 / H.1: 4 [CLS] tokens prepended to each row, TFrow with RoPE, only the [CLS] tokens are queries
    in the last block, and their outputs are concatenated into a 4d = 512 row embedding (after the output
    LayerNorm of the code)."""
    out, row = claim_out[variant], models[variant].row_interactor
    m = int(out["preprocess_num_columns"][0])
    assert out["rows_0_probs"].shape[-2:] == (4 + m, 4 + m)  # every token is a query
    assert out["rows_2_probs"].shape[-2:] == (4, 4 + m)  # the last block: CLS queries only
    assert row.tf_row.rope is not None
    with torch.no_grad():
        cls = row.out_ln(torch.from_numpy(out["rows_2_output"][:, 0, :4])).flatten(-2).numpy()
    close(out["row_embedding"][:, 0], cls, atol=1e-5)
    assert out["row_embedding"].shape[-1] == 512


@pytest.mark.parametrize("variant", VARIANTS)
def test_claim_test_rows_attend_to_train_rows(claim_out, variant):
    """Sec. 3: "test samples attend to training samples for prediction" (every ICL layer), and in TFcol the
    inducing points aggregate the training rows only."""
    out = claim_out[variant]
    t = int(train_size(variant, "iris" if variant == "classifier" else "diabetes"))
    for l in range(ICL_LAYERS):
        assert (out[f"layer_{l}_attn_probs"][..., t:] == 0).all()
        close(out[f"layer_{l}_attn_probs"].sum(-1), np.ones(out[f"layer_{l}_attn_probs"].shape[:-1]), atol=1e-5)
    assert (out["columns_0_inducing_probs"][..., t:] == 0).all()


def test_claim_quantile_regression(claim_out):
    """Sec. 3: "predicts 999 quantiles at probability levels α ∈ {0.001, …, 0.999}", monotone by sorting
    (the default), and "for point estimation we simply average the predicted quantiles". The app's median
    and 10–90% interval are the quantiles at α = 0.5, 0.1 and 0.9."""
    out = claim_out["regressor"]
    q = out["final_quantiles"]
    assert q.shape[-1] == 999 and (np.diff(q, axis=-1) >= 0).all()
    close(out["final_mean"], q.mean(-1), atol=1e-3)
    alpha = np.arange(1, 1000) / 1000
    for name, level in (("final_median", 0.5), ("final_lower", 0.1), ("final_upper", 0.9)):
        np.testing.assert_array_equal(out[name], q[..., np.argmin(np.abs(alpha - level))])


def test_claim_norms(models):
    """Sec. A.4 / Table A.1: pre-norm LayerNorm everywhere, with bias for classification and without
    ("bias-free") for regression."""
    for variant, bias in (("classifier", True), ("regressor", False)):
        norms = [mod for mod in models[variant].modules() if isinstance(mod, torch.nn.LayerNorm)]
        assert len(norms) > 30 and all((n.bias is not None) == bias for n in norms)
        assert all(n.weight is not None for n in norms)
