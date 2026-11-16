"""Parity tests for the trimmed Kumo Tabular against tests/fixtures/kumo_tabular_reference.npz,
which scripts/make_reference_kumo_tabular.py writes from the upstream code
(structured-data-models, pinned in pyproject.toml's `reference` group)."""
import numpy as np
import pytest
import torch

from tfm_kumo_tabular import load_model
from tfm_kumo_tabular.loader import CHECKPOINTS, IGNORED_KEYS, download_checkpoint, sha256_file
from tfm_kumo_tabular.preprocessing import Preprocessor, preprocess

from tfm_viz import FIXTURES_DIR
from tfm_viz.exporters import kumo_tabular
from tfm_viz.exporters.kumo_tabular import CHECKPOINT, ICL_LAYERS as GRAPH_ICL_LAYERS, OUTPUT_NAMES, KumoGraph

import onnx_parity

ATOL = 1e-4  # logits, probabilities, attention maps
# The pre-norm residual stream grows (|x| up to ~20) and float32 rounding differs between the hand-written
# attention and upstream's scaled_dot_product_attention, so stream tensors get a scale-aware tolerance.
STREAM_ATOL, STREAM_RTOL = 1e-4, 1e-5
# ONNX vs torch: onnxruntime's and torch's float32 kernels drift apart through the large pre-norm stream, and
# the per-head RMSNorm rescales that drift in late ICL keys (|k| < 4, measured up to 1.2e-4 beyond 3e-5·max|t|),
# so v1's 1e-4 + 1e-5·max|t| becomes 3e-4 + 3e-5·max|t|. Probabilities agree to ~3e-5 and are held to 1e-4.
ONNX_ATOL, ONNX_RTOL = 3e-4, 3e-5
REFERENCE = np.load(FIXTURES_DIR / "kumo_tabular_reference.npz")
RUNS = list(REFERENCE["runs"])
MEMBERS = [(run, b) for run in RUNS for b in range(REFERENCE[f"{run}__x_raw"].shape[0])]
ENCODER_LAYERS, ICL_LAYERS = 4, 12


def ref(run: str, key: str, member: int | None = None) -> np.ndarray:
    return REFERENCE[f"{run}__{key}" if member is None else f"{run}__m{member}__{key}"]


def train_size(run: str) -> int:
    return int(ref(run, "train_size"))


@pytest.fixture(scope="module")
def model():
    return load_model(CHECKPOINT)


def capture(model) -> tuple[dict[str, torch.Tensor], list]:
    """Forward hooks on every hook point (nn.Identity), keyed by module name."""
    captured, handles = {}, []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Identity) and name:
            handles.append(module.register_forward_hook(
                lambda _m, _a, out, name=name: captured.__setitem__(name, out.detach())))
    return captured, handles


@pytest.fixture(scope="module")
def hooks(model) -> dict[tuple[str, int], dict[str, np.ndarray]]:
    """Every hook point of the trimmed model run on upstream's preprocessed x, per member."""
    results = {}
    for run, b in MEMBERS:
        captured, handles = capture(model)
        x = torch.from_numpy(ref(run, "x", b))[None]
        y = torch.from_numpy(ref(run, "y")[b:b + 1]).long()
        with torch.no_grad():
            model(x, y, torch.tensor(train_size(run)))
        for h in handles:
            h.remove()
        results[run, b] = {k: v[0].numpy() for k, v in captured.items()}
    return results


def close(actual, expected, atol=ATOL):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def close_stream(actual, expected):
    """1e-4 + 1e-5 · max|expected|, like the ONNX-vs-torch tolerance."""
    close(actual, expected, atol=STREAM_ATOL + STREAM_RTOL * float(np.abs(expected).max()))


# --- checkpoint ---------------------------------------------------------------------------------

def test_checkpoint_is_the_released_file():
    assert sha256_file(CHECKPOINT) == CHECKPOINTS["small"][1]


def test_download_rejects_a_wrong_file(tmp_path):
    source = tmp_path / "source.pt"
    source.write_bytes(b"not the checkpoint")
    target = tmp_path / "weights" / "classifier.pt"
    with pytest.raises(RuntimeError, match="sha256"):
        download_checkpoint(target, source.as_uri())
    assert not target.exists() and not target.with_suffix(".pt.part").exists()
    assert download_checkpoint(target, source.as_uri(), sha256_file(source)).read_bytes() == b"not the checkpoint"


def test_checkpoint_loads_strict(model):
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    assert set(model.state_dict()) == set(state) - IGNORED_KEYS


# --- preprocessing ------------------------------------------------------------------------------

@pytest.mark.parametrize("run,b", MEMBERS)
def test_preprocess_reference(run, b):
    x = preprocess(torch.from_numpy(ref(run, "x_raw")[b]), train_size(run))
    np.testing.assert_allclose(x.numpy(), ref(run, "x", b), atol=1e-6, rtol=0)


@pytest.mark.parametrize("run", RUNS)
def test_preprocessor_module(run):
    """The graph version (float32, whole batch, columns compacted) against upstream (float64)."""
    with torch.no_grad():
        x, num_columns = Preprocessor()(torch.from_numpy(ref(run, "x_raw")), torch.tensor(train_size(run)))
    for b in range(x.shape[0]):
        expected = ref(run, "x", b)
        assert int(num_columns[b]) == expected.shape[1]
        close(x[b, :, :expected.shape[1]].numpy(), expected, atol=1e-5)
        assert (x[b, :, expected.shape[1]:] == 0).all()


def test_wine_nan_drops_columns():
    """add_missing() makes member 0 drop two columns (constant, all NaN on train rows)."""
    assert ref("wine_nan", "x", 0).shape[1] == ref("wine_nan", "x_raw").shape[2] - 2
    assert ref("wine_nan", "x", 1).shape[1] == ref("wine_nan", "x_raw").shape[2]


# --- model on upstream's preprocessed input -----------------------------------------------------

@pytest.mark.parametrize("run,b", MEMBERS)
def test_logits(hooks, run, b):
    close(hooks[run, b]["icl_block.logits"][train_size(run):], ref(run, "logits", b))


@pytest.mark.parametrize("run,b", MEMBERS)
def test_cell_embedding(hooks, run, b):
    close_stream(hooks[run, b]["row_embedding.cell_embedding.output"], ref(run, "cells", b))


@pytest.mark.parametrize("run,b", MEMBERS)
def test_encoder_layers(hooks, run, b):
    h = hooks[run, b]
    for e in range(ENCODER_LAYERS):
        close_stream(h[f"row_embedding.col_output.{e}"], ref(run, f"col_{e}", b))
        close_stream(h[f"row_embedding.row_output.{e}"], ref(run, f"row_{e}", b))
    close_stream(h["row_embedding.col_blocks.0.inducing_block.output"], ref(run, "induced_0", b))
    close_stream(h["row_embedding.output"], ref(run, "row_embedding", b))


@pytest.mark.parametrize("run,b", MEMBERS)
def test_icl_layers(hooks, run, b):
    h, t = hooks[run, b], train_size(run)
    for l in range(ICL_LAYERS):
        out = h[f"icl_block.layers.{l}.output"]
        close_stream(out[t:] if l == ICL_LAYERS - 1 else out, ref(run, f"icl_{l}", b))


@pytest.mark.parametrize("run,b", MEMBERS)
def test_attention_maps(hooks, run, b):
    h, t = hooks[run, b], train_size(run)
    for l in range(ICL_LAYERS):
        probs = h[f"icl_block.layers.{l}.attn.probs"]  # (H, rows, rows)
        expected = ref(run, f"icl{l}_probs", b)  # (H, rows or test rows, train rows)
        close(probs[:, -expected.shape[1]:, :t], expected)
        assert (probs[:, :, t:] == 0).all()
    for e in range(ENCODER_LAYERS):
        close(h[f"row_embedding.row_blocks.{e}.attn.probs"], ref(run, f"row{e}_probs", b))
    close(h["row_embedding.col_blocks.0.inducing_block.attn.probs"][..., :t], ref(run, "col0_inducing_probs", b))
    close(h["row_embedding.col_blocks.0.output_block.attn.probs"], ref(run, "col0_output_probs", b))


@pytest.mark.parametrize("run,b", MEMBERS)
def test_query_key_value(hooks, run, b):
    """Layer 0: the scaled query, key and value that enter attention (RoPE, QK norm, scaling)."""
    h, t = hooks[run, b], train_size(run)
    close(h["icl_block.layers.0.attn.q"], ref(run, "icl0_q", b))
    close(h["icl_block.layers.0.attn.k"][:, :t], ref(run, "icl0_k", b))
    close(h["icl_block.layers.0.attn.v"][:, :t], ref(run, "icl0_v", b))
    for part in "qkv":
        close(h[f"row_embedding.row_blocks.0.attn.{part}"], ref(run, f"row0_{part}", b))


# --- hook chain ---------------------------------------------------------------------------------

def test_hook_chain(hooks):
    h = hooks["wine", 0]
    for prefix in ("icl_block.layers.3", "row_embedding.row_blocks.1", "row_embedding.col_blocks.2.output_block"):
        a = f"{prefix}.attn"
        close(h[f"{a}.context"], h[f"{a}.probs"] @ h[f"{a}.v"], atol=1e-5)
        close(h[f"{prefix}.attn_residual"], h[f"{prefix}.input"] + h[f"{a}.out"], atol=1e-5)
        close(h[f"{prefix}.output"], h[f"{prefix}.attn_residual"] + h[f"{prefix}.mlp_out"], atol=1e-5)
        close(h[f"{a}.probs"].sum(-1), 1.0, atol=1e-5)
    a = "row_embedding.row_blocks.1.attn"  # gated log scaling
    close(h[f"{a}.q"], h[f"{a}.q_norm"] * h[f"{a}.q_scale"] * h[f"{a}.q_gate"], atol=1e-5)
    a = "icl_block.layers.3.attn"  # log scaling
    close(h[f"{a}.q"], h[f"{a}.q_norm"] * h[f"{a}.q_scale"], atol=1e-5)
    close(h["icl_block.layers.0.input"], h["icl_block.input"])
    for l in range(1, ICL_LAYERS):
        close(h[f"icl_block.layers.{l}.input"], h[f"icl_block.layers.{l - 1}.output"])


# --- whole pipeline from raw features -----------------------------------------------------------

def pipeline(model, x_raw: np.ndarray, y: np.ndarray, t: int) -> np.ndarray:
    """Raw (batch, rows, F) -> class probabilities (batch, rows, classes) like upstream's output."""
    num_classes = int(y.max()) + 1
    with torch.no_grad():
        x, num_columns = Preprocessor()(torch.from_numpy(x_raw), torch.tensor(t))
        logits = model(x, torch.from_numpy(y).long(), torch.tensor(t), num_columns)
    return logits[..., :num_classes].softmax(-1).numpy()


@pytest.mark.parametrize("run", RUNS)
def test_probs_from_raw(model, run):
    """Preprocessor + model on the whole batch at once (members with different kept columns are
    padded and masked) against upstream's per-table probabilities."""
    t = train_size(run)
    probs = pipeline(model, ref(run, "x_raw"), ref(run, "y"), t)
    for b in range(probs.shape[0]):
        close(probs[b, t:], ref(run, "probs", b))


def test_test_rows_are_independent(model):
    """Blog: each prediction depends only on the context and on the row itself."""
    x, y, t = ref("iris", "x_raw"), ref("iris", "y"), train_size("iris")
    probs = pipeline(model, x, y, t)
    shuffled = x.copy()
    shuffled[0, t + 1:] = x[0, t + 1:][::-1] * 1.7  # change every other test row
    close(pipeline(model, shuffled, y, t)[0, t], probs[0, t], atol=1e-6)


def test_dropped_column_changes_nothing(model):
    """A constant column is dropped by preprocessing, so the predictions stay the same."""
    x, y, t = ref("wine", "x_raw"), ref("wine", "y"), train_size("wine")
    padded = np.concatenate([x[:, :, :5], np.full(x.shape[:2] + (1,), 3.0, np.float32), x[:, :, 5:]], axis=-1)
    padded[:, t:, 5] = 9.0  # test values differ, the train rows decide
    close(pipeline(model, padded, y, t), pipeline(model, x, y, t), atol=1e-5)


# --- the exported graph -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def graph(model) -> KumoGraph:
    return KumoGraph(model).eval()


def graph_inputs(run: str, y: np.ndarray | None = None) -> dict[str, torch.Tensor]:
    """The graph's (rows, batch, ...) inputs for a fixture run."""
    y = ref(run, "y").T if y is None else y
    return {"x": torch.from_numpy(ref(run, "x_raw").transpose(1, 0, 2).copy()),
            "y": torch.from_numpy(y.astype(np.float32)), "train_size": torch.tensor(train_size(run)),
            "num_classes": torch.tensor(int(ref(run, "y").max()) + 1)}


def run_graph(graph, inputs: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    with torch.no_grad():
        return {k: v.numpy() for k, v in zip(OUTPUT_NAMES, graph(*inputs.values()))}


@pytest.mark.parametrize("run", RUNS)
def test_graph_from_raw_features(graph, run):
    """Upstream's probabilities from raw features; the readout, the logit lens and accuracy."""
    t, out = train_size(run), run_graph(graph, graph_inputs(run))
    y, k = ref(run, "y").T, int(ref(run, "y").max()) + 1
    for b in range(y.shape[1]):
        close(out["final_probs"][t:, b, :k], ref(run, "probs", b))
    assert np.all(out["final_probs"][..., k:] == 0)
    for prefix in [f"layer_{l}_probe" for l in range(GRAPH_ICL_LAYERS)] + ["final"]:
        expected = torch.from_numpy(out[f"{prefix}_logits"][..., :k]).softmax(-1).numpy()
        close(out[f"{prefix}_probs"][..., :k], expected, atol=1e-6)
        np.testing.assert_array_equal(out[f"{prefix}_pred"], expected.argmax(-1))
        close(out[f"{prefix}_accuracy"], (expected[t:].argmax(-1) == y[t:]).mean(axis=0), atol=1e-6)
    # the raw logit lens of the last layer is the model's own prediction
    np.testing.assert_array_equal(out[f"layer_{GRAPH_ICL_LAYERS - 1}_probe_logits"], out["final_logits"])


def test_graph_ignores_test_labels(graph):
    inputs = graph_inputs("iris")
    t = int(inputs["train_size"])
    out = run_graph(graph, inputs)
    inputs["y"] = inputs["y"].clone()
    inputs["y"][t:] = -1
    unknown = run_graph(graph, inputs)
    np.testing.assert_array_equal(unknown["final_logits"], out["final_logits"])
    assert np.isnan(unknown["final_accuracy"]).all()


def test_graph_test_rows_in_chunks(graph):
    """The web app's decision regions run grid points as test rows in chunks next to the train
    rows: every probability (final and per lens) is the same as with all test rows at once."""
    inputs = graph_inputs("wine_nan")
    t, n = int(inputs["train_size"]), inputs["x"].shape[0]
    whole = run_graph(graph, inputs)
    middle = t + (n - t) // 2
    for rows in (slice(t, middle), slice(middle, None)):
        keep = torch.cat([torch.arange(t), torch.arange(n)[rows]])
        part = run_graph(graph, {**inputs, "x": inputs["x"][keep], "y": inputs["y"][keep]})
        for name in (n for n in OUTPUT_NAMES if n == "final_probs" or n.endswith("_probe_probs")):
            close(part[name][t:], whole[name][rows], atol=1e-5)


def test_graph_cell_features(graph):
    """Each cell's original features: groups c, c+1, c+3 (circular) over the kept features."""
    out = run_graph(graph, graph_inputs("wine_nan"))
    for b in range(2):
        kept = np.flatnonzero(out["preprocess_used_features"][b])
        n = len(kept)
        assert out["preprocess_num_columns"][b] == n == ref("wine_nan", "x", b).shape[1]
        expected = np.full((out["embedding_cell_features"].shape[1], 3), -1)
        for c in range(n):
            expected[c] = kept[[(c + s) % n for s in (0, 1, 3)]]
        np.testing.assert_array_equal(out["embedding_cell_features"][b], expected)


def test_graph_hooks_match_model(graph, hooks):
    """The graph's outputs are the model's hook points, reordered rows first."""
    out = run_graph(graph, graph_inputs("wine"))
    h = hooks["wine", 0]
    # the graph preprocesses in float32 itself (the hooks ran on upstream's float64 result)
    close_stream(out["encoder_2_col_output"][:, 0], h["row_embedding.col_output.2"].transpose(1, 0, 2))
    close(out["encoder_1_row_probs"][:, 0], h["row_embedding.row_blocks.1.attn.probs"])
    close(out["encoder_0_col_inducing_probs"][0], h["row_embedding.col_blocks.0.inducing_block.attn.probs"])
    close(out["layer_4_attn_q_scale"][0], h["icl_block.layers.4.attn.q_scale"][:, 0, 0], atol=1e-6)
    close(out["encoder_3_row_q_scale"][0], h["row_embedding.row_blocks.3.attn.q_scale"][0, :, 0, 0], atol=1e-6)
    close_stream(out["layer_7_output"][:, 0], h["icl_block.layers.7.output"])


@pytest.mark.parametrize("run", RUNS)
def test_graph_column_attention_rollout(graph, run):
    """encoder_0_col_attention = mean_h(rows <- points) @ mean_h(points <- train rows), from upstream's maps."""
    t, out = train_size(run), run_graph(graph, graph_inputs(run))
    rollout = out["encoder_0_col_attention"]  # (B, cells, rows, rows)
    for b in range(rollout.shape[0]):
        inducing = ref(run, "col0_inducing_probs", b)  # (cells, heads, points, train rows)
        expected = ref(run, "col0_output_probs", b).mean(1) @ inducing.mean(1)
        cells = expected.shape[0]
        close(rollout[b, :cells, :, :t], expected)
        close(rollout[b, :cells].sum(-1), np.ones(rollout.shape[1:3])[:cells], atol=1e-5)
    assert (rollout[..., t:] == 0).all()


@pytest.fixture(scope="module")
def onnx_session(tmp_path_factory):
    return onnx_parity.onnx_session(kumo_tabular.build(), tmp_path_factory.mktemp("onnx"))


@pytest.mark.parametrize("dataset,rows,train_size,batch,features",
                         [("iris", 60, 50, 1, 4), ("wine", 45, 20, 2, 12), ("breast_cancer", 80, 60, 1, 7)])
def test_onnx_matches_torch(onnx_session, graph, dataset, rows, train_size, batch, features):
    inputs = kumo_tabular.sample_inputs(rows=rows, train_size=train_size, batch=batch, seed=7, dataset=dataset)
    inputs["x"] = inputs["x"][..., :features].contiguous()
    assert_onnx_matches_torch(onnx_session, graph, inputs)


def test_onnx_matches_torch_with_dropped_columns(onnx_session, graph):
    """NaNs and members that keep different numbers of features (the wine_nan reference run)."""
    inputs = graph_inputs("wine_nan")
    assert np.isnan(inputs["x"].numpy()).any()
    assert_onnx_matches_torch(onnx_session, graph, inputs)


def assert_onnx_matches_torch(onnx_session, graph, inputs: dict[str, torch.Tensor]) -> None:
    onnx_parity.assert_onnx_matches_torch(onnx_session, graph, OUTPUT_NAMES, inputs, atol=ONNX_ATOL,
                                          rtol=ONNX_RTOL, probs_atol=ATOL)


# --- claims of the paper (the Kumo Tabular blog post and figure; docs/kumo_tabular_paper_check.md) ------

@pytest.fixture(scope="module")
def iris_out(graph) -> dict[str, np.ndarray]:
    return run_graph(graph, graph_inputs("iris"))


def test_claim_label_embedding_on_context_cells(iris_out):
    """"Every token in the context receives a label embedding": the same vector on every cell of a
    train row, nothing on test rows."""
    t = train_size("iris")
    label = iris_out["embedding_cells"] - iris_out["embedding_cell_tokens"]
    assert np.abs(label[t:]).max() == 0
    close(label[:t], np.broadcast_to(label[:t, :, :1], label[:t].shape), atol=1e-6)
    assert np.abs(label[:t]).max() > 0.1


def test_claim_cls_tokens_skip_column_attention(iris_out):
    """Figure: "[CLS] skip column attention": the readout tokens enter each row block unchanged."""
    for e in range(1, ENCODER_LAYERS):
        np.testing.assert_array_equal(iris_out[f"encoder_{e}_row_input"][:, :, :4],
                                      iris_out[f"encoder_{e - 1}_row_output"][:, :, :4])


def test_claim_last_row_attention_reads_out_cls_only(iris_out):
    """Figure: "Row attn K: read-out, queries: [CLS] only"."""
    assert iris_out[f"encoder_{ENCODER_LAYERS - 1}_row_probs"].shape[3] == 4
    assert iris_out["encoder_0_row_probs"].shape[3] == 4 + iris_out["preprocess_num_columns"][0]


def test_claim_length_aware_temperature(graph, model):
    """"Scales every query by a temperature that grows with the logarithm of the number of keys, with a
    coefficient learned separately for each attention head": ICL keys = train rows, row attention keys =
    the row's tokens (4 readouts + cells)."""
    a = run_graph(graph, kumo_tabular.sample_inputs(rows=60, train_size=50))
    b = run_graph(graph, kumo_tabular.sample_inputs(rows=60, train_size=20))
    close(a["layer_3_attn_q_scale"] / b["layer_3_attn_q_scale"], np.log(50) / np.log(20), atol=1e-5)
    head_scale = model.row_embedding.row_blocks[0].attn.sdpa.query_scaling.head_scale.detach().numpy()
    close(a["encoder_0_row_q_scale"][0] / head_scale, np.log(4 + 4), atol=1e-5)
    assert len(set(np.round(head_scale, 6))) == len(head_scale)  # one coefficient per head
