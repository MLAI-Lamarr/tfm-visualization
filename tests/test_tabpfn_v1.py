"""Parity tests for the trimmed TabPFN v1 against tests/fixtures/tabpfn_v1_reference.npz,
which scripts/make_reference.py writes from the original code in ../is_one_layer_enough."""
import numpy as np
import pytest
import torch

from tfm_tabpfn_v1 import load_model, preprocess
from tfm_tabpfn_v1.loader import IGNORED_KEYS

from tfm_viz import FIXTURES_DIR
from tfm_viz.exporters import tabpfn_v1
from tfm_viz.exporters.tabpfn_v1 import NUM_LAYERS, OUTPUT_NAMES, HookedTabPFN, load_probes

ATOL = 1e-4
REFERENCE = np.load(FIXTURES_DIR / "tabpfn_v1_reference.npz")
RUNS = list(REFERENCE["runs"])


def ref(run: str, key: str) -> np.ndarray:
    return REFERENCE[f"{run}__{key}"]


@pytest.fixture(scope="module")
def hooked() -> HookedTabPFN:
    model, _ = load_model(tabpfn_v1.CHECKPOINT)
    return HookedTabPFN(model, load_probes(model)).eval()


def run_inputs(run: str) -> tuple[torch.Tensor, ...]:
    return (torch.from_numpy(ref(run, "x")), torch.from_numpy(ref(run, "y")),
            torch.tensor(int(ref(run, "train_size"))), torch.from_numpy(ref(run, "layer_weights")))


@pytest.fixture(scope="module")
def outputs(hooked) -> dict[str, dict[str, np.ndarray]]:
    results = {}
    with torch.no_grad():
        for run in RUNS:
            results[run] = {k: v.numpy() for k, v in zip(OUTPUT_NAMES, hooked(*run_inputs(run)))}
    return results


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


@pytest.fixture(scope="module")
def onnx_session(tmp_path_factory, hooked):
    ort = pytest.importorskip("onnxruntime")
    spec = tabpfn_v1.build()
    path = tmp_path_factory.mktemp("onnx") / "tabpfn_v1.onnx"
    with torch.no_grad():
        torch.onnx.export(spec.module, tuple(spec.sample_inputs.values()), path,
                          input_names=spec.input_names, output_names=spec.output_names,
                          dynamic_axes=spec.dynamic_axes, opset_version=17, dynamo=False)
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("rows,train_size,batch", [(30, 12, 1), (80, 55, 3)])
def test_onnx_matches_torch(onnx_session, hooked, rows, train_size, batch):
    inputs = tabpfn_v1.sample_inputs(rows=rows, train_size=train_size, batch=batch, seed=7)
    inputs["layer_weights"] = torch.from_numpy(np.random.default_rng(0).uniform(0, 1.5, (NUM_LAYERS, 4)).astype(np.float32))
    with torch.no_grad():
        expected = [t.numpy() for t in hooked(*inputs.values())]
    got = onnx_session.run(list(OUTPUT_NAMES), {k: v.numpy() for k, v in inputs.items()})
    for name, a, b in zip(OUTPUT_NAMES, got, expected):
        assert a.shape == b.shape, name
        # float32 drift grows with the tensor's scale (attn_scores reach a few hundred).
        np.testing.assert_allclose(a, b, atol=ATOL + 1e-5 * np.abs(b).max(), rtol=0, err_msg=name)
