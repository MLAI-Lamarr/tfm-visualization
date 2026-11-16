"""Parity tests for the trimmed TabPFN v1 against tests/fixtures/tabpfn_v1_reference.npz,
which scripts/make_reference.py writes from the original code in ../is_one_layer_enough."""
import numpy as np
import pytest
import torch

from tfm_tabpfn_v1 import Preprocessor, load_model, preprocess
from tfm_tabpfn_v1.loader import CHECKPOINT_SHA256, IGNORED_KEYS, download_checkpoint, sha256_file

from tfm_viz import FIXTURES_DIR
from tfm_viz.data import sample_task
from tfm_viz.exporters import tabpfn_v1
from tfm_viz.exporters.tabpfn_v1 import (MODEL_OUTPUT_NAMES, NUM_LAYERS, OUTPUT_NAMES, SOFTMAX_TEMPERATURE,
                                         HookedTabPFN, TabPFNGraph, load_probes)

import onnx_parity

ATOL = 1e-4
REFERENCE = np.load(FIXTURES_DIR / "tabpfn_v1_reference.npz")
RUNS = list(REFERENCE["runs"])


def ref(run: str, key: str) -> np.ndarray:
    return REFERENCE[f"{run}__{key}"]


@pytest.fixture(scope="module")
def hooked() -> HookedTabPFN:
    model, _ = load_model(tabpfn_v1.CHECKPOINT)
    return HookedTabPFN(model, load_probes(model)).eval()


@pytest.fixture(scope="module")
def graph() -> TabPFNGraph:
    model, _ = load_model(tabpfn_v1.CHECKPOINT)
    return TabPFNGraph(model, load_probes(model)).eval()


def run_inputs(run: str) -> tuple[torch.Tensor, ...]:
    return (torch.from_numpy(ref(run, "x")), torch.from_numpy(ref(run, "y")),
            torch.tensor(int(ref(run, "train_size"))), torch.from_numpy(ref(run, "layer_weights")))


@pytest.fixture(scope="module")
def outputs(hooked) -> dict[str, dict[str, np.ndarray]]:
    results = {}
    with torch.no_grad():
        for run in RUNS:
            results[run] = {k: v.numpy() for k, v in zip(MODEL_OUTPUT_NAMES, hooked(*run_inputs(run)))}
    return results


def test_checkpoint_is_the_released_file():
    assert sha256_file(tabpfn_v1.CHECKPOINT) == CHECKPOINT_SHA256


def test_download_rejects_a_wrong_file(tmp_path):
    source = tmp_path / "source.cpkt"
    source.write_bytes(b"not the checkpoint")
    target = tmp_path / "weights" / "model.cpkt"
    with pytest.raises(RuntimeError, match="sha256"):
        download_checkpoint(target, source.as_uri())
    assert not target.exists() and not target.with_suffix(".cpkt.part").exists()
    assert download_checkpoint(target, source.as_uri(), sha256_file(source)).read_bytes() == b"not the checkpoint"


def test_checkpoint_loads_strict():
    model, _ = load_model(tabpfn_v1.CHECKPOINT)  # strict=True inside
    state = torch.load(tabpfn_v1.CHECKPOINT, map_location="cpu", weights_only=True)[0]
    expected = {k.removeprefix("module.") for k in state} - IGNORED_KEYS
    assert set(model.state_dict()) == expected


@pytest.mark.parametrize("run", [r for r in RUNS if "_w_" not in r])
def test_preprocessing(run):
    x_raw, train_size = ref(run, "x_raw"), int(ref(run, "train_size"))
    x = torch.cat([preprocess(torch.from_numpy(x_raw[:, b:b + 1]), train_size) for b in range(x_raw.shape[1])], 1)
    np.testing.assert_allclose(x.numpy(), ref(run, "x"), atol=1e-6)


@pytest.mark.parametrize("run", RUNS)
def test_final_logits(outputs, run):
    train_size = int(ref(run, "train_size"))
    np.testing.assert_allclose(outputs[run]["final_logits"][train_size:], ref(run, "final_logits"), atol=ATOL)


@pytest.mark.parametrize("run", RUNS)
def test_embedding_and_layer_outputs(outputs, run):
    out = outputs[run]
    np.testing.assert_allclose(out["embedding"], ref(run, "embedding"), atol=ATOL)
    for l in range(NUM_LAYERS):
        np.testing.assert_allclose(out[f"layer_{l}_output"], ref(run, "layer_outputs")[l], atol=ATOL, err_msg=f"layer {l}")


@pytest.mark.parametrize("run", RUNS)
def test_per_head_attention(outputs, run):
    train_size = int(ref(run, "train_size"))
    for l in range(NUM_LAYERS):
        probs = outputs[run][f"layer_{l}_attn_probs"]
        np.testing.assert_allclose(probs[..., :train_size], ref(run, "attn")[l], atol=ATOL, err_msg=f"layer {l}")
        assert np.all(probs[..., train_size:] == 0)


@pytest.mark.parametrize("run", RUNS)
def test_probe_logits(outputs, run):
    for l in range(NUM_LAYERS):
        np.testing.assert_allclose(outputs[run][f"layer_{l}_probe_logits"], ref(run, "probe_logits")[l],
                                   atol=ATOL, err_msg=f"layer {l}")


def test_layer_hooks_consistent(outputs):
    """post_attn and output are reproducible from the captured sublayer outputs."""
    out = outputs["cancer"]
    model, _ = load_model(tabpfn_v1.CHECKPOINT)
    layer = model.transformer_encoder.layers[5]
    with torch.no_grad():
        h = layer.norm1(torch.from_numpy(out["layer_4_output"] + out["layer_5_attn_out"]))
        np.testing.assert_allclose(h.numpy(), out["layer_5_post_attn"], atol=ATOL)
        o = layer.norm2(torch.from_numpy(out["layer_5_post_attn"] + out["layer_5_mlp_out"]))
        np.testing.assert_allclose(o.numpy(), out["layer_5_output"], atol=ATOL)


@pytest.mark.parametrize("run", ["cancer", "wine_w_random"])
def test_add_norm_hooks_consistent(outputs, run):
    """Each add & norm step follows from the previous one, with the run's residual weights."""
    out, train_size = outputs[run], int(ref(run, "train_size"))
    weights = ref(run, "layer_weights")
    model, _ = load_model(tabpfn_v1.CHECKPOINT)
    for l, layer in enumerate(model.transformer_encoder.layers):
        o = lambda h: out[f"layer_{l}_{h}"]
        np.testing.assert_array_equal(o("input"), out["embedding"] if l == 0 else out[f"layer_{l - 1}_output"])
        steps = (("attn", "input", "attn_out", layer.norm1, weights[l, :2], "post_attn"),
                 ("mlp", "post_attn", "mlp_out", layer.norm2, weights[l, 2:], "output"))
        for prefix, x, sublayer, norm, w, result in steps:
            w_row = np.where(np.arange(len(o(x))) < train_size, w[0], w[1])[:, None, None]
            s = o(x) + w_row * o(sublayer)
            np.testing.assert_allclose(o(f"{prefix}_residual"), s, atol=ATOL, err_msg=f"layer {l} {prefix}")
            np.testing.assert_allclose(o(f"{prefix}_norm_mean"), s.mean(-1, keepdims=True), atol=ATOL)
            np.testing.assert_allclose(o(f"{prefix}_norm_std"), np.sqrt(s.var(-1, keepdims=True) + norm.eps),
                                       atol=ATOL)
            n = (s - o(f"{prefix}_norm_mean")) / o(f"{prefix}_norm_std")
            np.testing.assert_allclose(o(f"{prefix}_normalized"), n, atol=ATOL, err_msg=f"layer {l} {prefix}")
            with torch.no_grad():
                expected = n * norm.weight.numpy() + norm.bias.numpy()
            np.testing.assert_allclose(o(result), expected, atol=ATOL, err_msg=f"layer {l} {prefix}")


@pytest.mark.parametrize("run", ["cancer", "wine_w_random"])
def test_attention_chain_consistent(outputs, run):
    """Each attention hook follows from the previous one, in every layer and head."""
    out, train_size = outputs[run], int(ref(run, "train_size"))
    model, _ = load_model(tabpfn_v1.CHECKPOINT)
    for l, layer in enumerate(model.transformer_encoder.layers):
        o = {h: torch.from_numpy(out[f"layer_{l}_{h}"]) for h in
             ("attn_q", "attn_k", "attn_v", "attn_scores", "attn_probs", "attn_context", "attn_out")}
        src = torch.from_numpy(out["embedding"] if l == 0 else out[f"layer_{l - 1}_output"])
        rows, batch, d = src.shape
        with torch.no_grad():
            qkv = torch.nn.functional.linear(src, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
            for t, name in zip(qkv.chunk(3, dim=-1), ("attn_q", "attn_k", "attn_v")):
                per_head = t.reshape(rows, batch, layer.nhead, -1).permute(1, 2, 0, 3)
                np.testing.assert_allclose(per_head, o[name], atol=ATOL, err_msg=f"layer {l} {name}")
            scores = o["attn_q"] @ o["attn_k"].transpose(-1, -2) / layer.head_dim ** 0.5
            np.testing.assert_allclose(scores, o["attn_scores"], atol=ATOL, err_msg=f"layer {l} scores")
            probs = o["attn_scores"][..., :train_size].softmax(dim=-1)
            np.testing.assert_allclose(probs, o["attn_probs"][..., :train_size], atol=ATOL, err_msg=f"layer {l} probs")
            np.testing.assert_allclose(o["attn_probs"] @ o["attn_v"], o["attn_context"], atol=ATOL,
                                       err_msg=f"layer {l} context")
            merged = o["attn_context"].permute(2, 0, 1, 3).reshape(rows, batch, d)
            np.testing.assert_allclose(layer.self_attn.out_proj(merged), o["attn_out"], atol=ATOL,
                                       err_msg=f"layer {l} attn_out")


def graph_inputs(run: str) -> tuple[torch.Tensor, ...]:
    y = ref(run, "y")
    num_classes = int(y.max()) + 1
    return (torch.from_numpy(ref(run, "x_raw")), torch.from_numpy(y), torch.tensor(int(ref(run, "train_size"))),
            torch.tensor(num_classes), torch.from_numpy(ref(run, "layer_weights")))


@pytest.mark.parametrize("run", [r for r in RUNS if "_w_" not in r])
def test_graph_preprocessor_matches_reference(run):
    x_raw, train_size = torch.from_numpy(ref(run, "x_raw")), torch.tensor(int(ref(run, "train_size")))
    with torch.no_grad():
        x = Preprocessor()(x_raw, train_size)
    np.testing.assert_allclose(x.numpy(), ref(run, "x"), atol=1e-5)


def test_graph_preprocessor_drops_constant_features():
    """A feature constant on the train rows is dropped, per batch member, like preprocess() does."""
    x_raw, _ = sample_task("wine", 30, 2, seed=4)
    x_raw[:20, 0, 3] = 2.5  # constant on the train rows of member 0 only
    x_raw[:20, 1, 0] = -1.0  # constant on the train rows of member 1 only
    x_raw = torch.from_numpy(x_raw)
    expected = torch.cat([preprocess(x_raw[:, b:b + 1], 20) for b in range(2)], dim=1)
    with torch.no_grad():
        x = Preprocessor()(x_raw, torch.tensor(20))
    np.testing.assert_allclose(x.numpy(), expected.numpy(), atol=1e-5)


@pytest.mark.parametrize("run", RUNS)
def test_graph_from_raw_features(graph, run):
    """The exported graph reproduces the paper's logits from raw features, and its readout is
    TabPFNClassifier's: test rows, first num_classes logits, / temperature, softmax."""
    train_size, num_classes = int(ref(run, "train_size")), int(ref(run, "y").max()) + 1
    with torch.no_grad():
        out = {k: v.numpy() for k, v in zip(OUTPUT_NAMES, graph(*graph_inputs(run)))}
    np.testing.assert_allclose(out["final_logits"][train_size:], ref(run, "final_logits"), atol=ATOL)
    for l in range(NUM_LAYERS):
        np.testing.assert_allclose(out[f"layer_{l}_probe_logits"], ref(run, "probe_logits")[l], atol=ATOL)

    y = ref(run, "y")
    for prefix in [f"layer_{l}_probe" for l in range(NUM_LAYERS)] + ["final"]:
        logits = torch.from_numpy(out[f"{prefix}_logits"][..., :num_classes])
        expected = torch.softmax(logits / SOFTMAX_TEMPERATURE, -1).numpy()
        np.testing.assert_allclose(out[f"{prefix}_probs"][..., :num_classes], expected, atol=1e-6, err_msg=prefix)
        assert np.all(out[f"{prefix}_probs"][..., num_classes:] == 0)
        np.testing.assert_array_equal(out[f"{prefix}_pred"], expected.argmax(-1))
        test_rows = slice(train_size, None)
        accuracy = (expected[test_rows].argmax(-1) == y[test_rows]).mean(axis=0)
        np.testing.assert_allclose(out[f"{prefix}_accuracy"], accuracy, atol=1e-6, err_msg=prefix)


def test_graph_accuracy_ignores_unknown_labels(graph):
    """Test-row labels never reach the model, and -1 labels are left out of the accuracy."""
    inputs = list(graph_inputs("iris"))
    train_size = int(inputs[2])
    with torch.no_grad():
        out = dict(zip(OUTPUT_NAMES, graph(*inputs)))
        inputs[1] = inputs[1].clone()
        inputs[1][train_size:train_size + 5] = -1
        out_unknown = dict(zip(OUTPUT_NAMES, graph(*inputs)))
    np.testing.assert_array_equal(out_unknown["final_logits"].numpy(), out["final_logits"].numpy())
    pred, y = out["final_pred"][train_size + 5:, 0].numpy(), inputs[1][train_size + 5:, 0].numpy()
    np.testing.assert_allclose(out_unknown["final_accuracy"].numpy(), [(pred == y).mean()], atol=1e-6)


def test_graph_test_rows_in_chunks(graph):
    """The web app's decision regions run grid points as test rows in chunks next to the train
    rows: every probability (final and per probe) is the same as with all test rows at once."""
    x, y, t, k, w = graph_inputs("wine_nan")
    t = int(t)
    probs = [n for n in OUTPUT_NAMES if n == "final_probs" or n.endswith("_probe_probs")]
    with torch.no_grad():
        whole = dict(zip(OUTPUT_NAMES, graph(x, y, torch.tensor(t), k, w)))
        middle = t + (x.shape[0] - t) // 2
        for rows in (slice(t, middle), slice(middle, None)):
            keep = torch.cat([torch.arange(t), torch.arange(x.shape[0])[rows]])
            part = dict(zip(OUTPUT_NAMES, graph(x[keep], y[keep], torch.tensor(t), k, w)))
            for name in probs:
                np.testing.assert_allclose(part[name][t:].numpy(), whole[name][rows].numpy(), atol=1e-5, err_msg=name)


@pytest.fixture(scope="module")
def onnx_session(tmp_path_factory):
    return onnx_parity.onnx_session(tabpfn_v1.build(), tmp_path_factory.mktemp("onnx"))


@pytest.mark.parametrize("dataset,rows,train_size,batch",
                         [("iris", 60, 50, 1), ("wine", 30, 12, 1), ("breast_cancer", 80, 55, 3)])
def test_onnx_matches_torch(onnx_session, graph, dataset, rows, train_size, batch):
    inputs = tabpfn_v1.sample_inputs(rows=rows, train_size=train_size, batch=batch, seed=7, dataset=dataset)
    inputs["layer_weights"] = torch.from_numpy(np.random.default_rng(0).uniform(0, 1.5, (NUM_LAYERS, 4)).astype(np.float32))
    assert_onnx_matches_torch(onnx_session, graph, inputs)


def test_onnx_matches_torch_with_missing_values(onnx_session, graph):
    """NaN cells, and features kept or dropped because of them (the wine_nan reference run)."""
    names = ("x", "y", "train_size", "num_classes", "layer_weights")
    inputs = dict(zip(names, graph_inputs("wine_nan")))
    assert np.isnan(inputs["x"].numpy()).any()
    assert_onnx_matches_torch(onnx_session, graph, inputs)


def assert_onnx_matches_torch(onnx_session, graph, inputs: dict[str, torch.Tensor]) -> None:
    # attn_scores reach a few hundred: the tolerance grows with the tensor's scale
    onnx_parity.assert_onnx_matches_torch(onnx_session, graph, OUTPUT_NAMES, inputs, atol=ATOL, rtol=1e-5)
