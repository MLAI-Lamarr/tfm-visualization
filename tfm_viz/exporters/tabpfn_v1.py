"""TabPFN v1 exporter. The ONNX graph runs the whole pipeline on raw features: preprocessing,
the trimmed model with forward hooks on its hook points, the per-layer probes on the captured
layer outputs, and the classification readout (probabilities, predicted class, accuracy) of
every probe and of the final decoder."""
import copy

import torch
from torch import nn

from tfm_tabpfn_v1 import WEIGHT_COLUMNS, Preprocessor, TransformerModel, load_model
from tfm_tabpfn_v1.loader import CHECKPOINT_NAME

from tfm_viz import WEIGHTS_DIR
from tfm_viz.data import sample_task
from tfm_viz.exporters.base import ExportSpec, HookCapture
from tfm_viz.exporters.readout import READOUT_SUFFIXES, readout
from tfm_viz.structure import SECTION_INPUT, add_norm_breakdown, stage

CHECKPOINT = WEIGHTS_DIR / "tabpfn_v1" / CHECKPOINT_NAME
NUM_LAYERS = 12
# decoder_layer_k was trained on layer k's output. decoder_layer_12 is an untrained copy
# of the base decoder and is not used.
PROBE_LAYERS = range(NUM_LAYERS)
PREPROCESS_HOOKS = ("normalized", "used_features", "outliers_removed", "output")
LAYER_HOOKS = ("input", "attn_q", "attn_k", "attn_v", "attn_scores", "attn_probs", "attn_context",
               "attn_out", "attn_residual", "attn_norm_mean", "attn_norm_std", "attn_normalized", "post_attn",
               "mlp_out", "mlp_residual", "mlp_norm_mean", "mlp_norm_std", "mlp_normalized", "output")
# Layer hooks shaped (rows, batch, ...) among the attn_* ones; the others are per head
ATTN_ROW_HOOKS = ("attn_out", "attn_residual", "attn_norm_mean", "attn_norm_std", "attn_normalized")
# TabPFNClassifier's default softmax_temperature
SOFTMAX_TEMPERATURE = 0.8

# Outputs of HookedTabPFN (preprocessed input -> hooks and logits)
MODEL_OUTPUT_NAMES = (
    ["embedding"]
    + [f"layer_{l}_{h}" for l in range(NUM_LAYERS) for h in (*LAYER_HOOKS, "probe_logits")]
    + ["final_logits"]
)
# Outputs of the exported graph (raw input -> everything)
OUTPUT_NAMES = (
    [f"preprocess_{h}" for h in PREPROCESS_HOOKS]
    + ["embedding"]
    + [f"layer_{l}_{h}" for l in range(NUM_LAYERS)
       for h in (*LAYER_HOOKS, "probe_logits", *(f"probe_{s}" for s in READOUT_SUFFIXES))]
    + ["final_logits", *(f"final_{s}" for s in READOUT_SUFFIXES)]
)


def probe_path(layer: int):
    return WEIGHTS_DIR / "tabpfn_v1" / "decoder" / f"decoder_layer_{layer}.pth"


def load_probes(model: TransformerModel) -> list[nn.Module]:
    probes = []
    for l in PROBE_LAYERS:
        probe = copy.deepcopy(model.decoder)
        probe.load_state_dict(torch.load(probe_path(l), map_location="cpu", weights_only=True))
        probes.append(probe.eval())
    return probes


class HookedTabPFN(nn.Module):
    """Runs the real model on preprocessed input and returns its logits together with every
    hooked intermediate and the probe logits, in MODEL_OUTPUT_NAMES order."""

    def __init__(self, model: TransformerModel, probes: list[nn.Module]):
        super().__init__()
        self.model = model
        self.probes = nn.ModuleList(probes)
        self.hooks = HookCapture()
        self.hooks.register(model.embedding, "embedding")
        for l, layer in enumerate(model.transformer_encoder.layers):
            for h in LAYER_HOOKS:
                self.hooks.register(getattr(layer, h), f"layer_{l}_{h}")

    def forward(self, x, y, train_size, layer_weights):
        final_logits = self.model(x, y, train_size, layer_weights)
        outputs = dict(self.hooks.take(), final_logits=final_logits)
        for l, probe in zip(PROBE_LAYERS, self.probes):
            outputs[f"layer_{l}_probe_logits"] = probe(outputs[f"layer_{l}_output"])
        return tuple(outputs[name] for name in MODEL_OUTPUT_NAMES)


class TabPFNGraph(nn.Module):
    """The exported graph: raw features -> preprocessing -> HookedTabPFN -> readouts, in
    OUTPUT_NAMES order."""

    def __init__(self, model: TransformerModel, probes: list[nn.Module]):
        super().__init__()
        self.preprocessor = Preprocessor(max_features=model.encoder.in_features)
        self.hooked = HookedTabPFN(model, probes)
        self.hooks = HookCapture()
        for h in PREPROCESS_HOOKS:
            self.hooks.register(getattr(self.preprocessor, h), f"preprocess_{h}")

    def forward(self, x, y, train_size, num_classes, layer_weights):
        x_model = self.preprocessor(x, train_size)
        outputs = self.hooks.take()
        outputs.update(zip(MODEL_OUTPUT_NAMES, self.hooked(x_model, y, train_size, layer_weights)))
        prefixes = [f"layer_{l}_probe" for l in PROBE_LAYERS] + ["final"]
        for prefix in prefixes:
            outputs.update(readout(prefix, outputs[f"{prefix}_logits"], y, train_size, num_classes,
                                   SOFTMAX_TEMPERATURE))
        return tuple(outputs[name] for name in OUTPUT_NAMES)


def sample_inputs(rows: int = 60, train_size: int = 50, batch: int = 1, seed: int = 0,
                  dataset: str = "iris") -> dict[str, torch.Tensor]:
    """Raw real-data inputs for the exported graph."""
    x_raw, y = sample_task(dataset, rows, batch, seed)
    return {
        "x": torch.from_numpy(x_raw),
        "y": torch.from_numpy(y),
        "train_size": torch.tensor(train_size, dtype=torch.int64),
        "num_classes": torch.tensor(int(y.max()) + 1, dtype=torch.int64),
        "layer_weights": torch.ones(NUM_LAYERS, len(WEIGHT_COLUMNS)),
    }


def structure(num_heads: int, max_features: int, max_classes: int) -> dict:
    """The structure spec (see tfm_viz/structure.py): the stages of the forward pass, in order."""
    return {
        "inputs": {"x": "features", "y": "labels", "train_size": "train_size",
                   "num_classes": "num_classes", "layer_weights": "default_layer_weights"},
        "limits": {"max_features": max_features, "max_classes": max_classes},
        "logit_lens": {"section": "layer", "source": "trained",
                       "accuracy": "layer_{layer}_probe_accuracy", "probs": "layer_{layer}_probe_probs"},
        "final": {"probs": "final_probs", "pred": "final_pred", "accuracy": "final_accuracy"},
        "sections": [
            {"id": "preprocess", "title": "Preprocessing", "role": "preprocessing", "per_layer": False, "stages": [
                stage("normalized", "Normalize", "preprocess_normalized", "row_vectors",
                      "(x − mean_train) / std_train", inputs={"from": SECTION_INPUT}),
                stage("used_features", "Drop constant features", "preprocess_used_features", "feature_mask",
                      "keep if min_train ≠ max_train", inputs={"from": SECTION_INPUT}),
                stage("outliers_removed", "Soft-clip outliers", "preprocess_outliers_removed", "row_vectors",
                      "clip beyond mean ± 4·std of the train inliers", inputs={"from": "normalized"}),
                stage("model_input", "Model input", "preprocess_output", "row_vectors",
                      "x · 100 / #used, zero-padded to 100", inputs={"from": "outliers_removed"}),
            ]},
            {"id": "embedding", "title": "Embedding", "role": "embedding", "per_layer": False, "stages": [
                stage("embedding", "Embedding", "embedding", "row_vectors", "x · W_x + y · W_y (train rows only)",
                      inputs={"from": SECTION_INPUT}),
            ]},
            {"id": "layer", "title": "Layer", "role": "layer", "per_layer": True,
             "layers": {"count": NUM_LAYERS, "heads": num_heads}, "stages": [
                stage("q", "Query", "layer_{layer}_attn_q", "query", "Q = x · W_Q",
                      inputs={"from": SECTION_INPUT}, part="Attention"),
                stage("k", "Key", "layer_{layer}_attn_k", "key", "K = x · W_K",
                      inputs={"from": SECTION_INPUT}, part="Attention"),
                stage("v", "Value", "layer_{layer}_attn_v", "value", "V = x · W_V",
                      inputs={"from": SECTION_INPUT}, part="Attention"),
                stage("scores", "Scores", "layer_{layer}_attn_scores", "attention_scores", "Q · Kᵀ / √d",
                      inputs={"query": "q", "key": "k"}, part="Attention"),
                stage("probs", "Attention", "layer_{layer}_attn_probs", "attention_probs",
                      "softmax over the train-row keys", inputs={"scores": "scores"}, part="Attention"),
                stage("context", "Context", "layer_{layer}_attn_context", "attention_context", "P · V",
                      inputs={"probs": "probs", "value": "v"}, part="Attention"),
                stage("attn_out", "Attention output", "layer_{layer}_attn_out", "row_vectors",
                      "concat(heads) · W_O", inputs={"from": "context"}, part="Attention"),
                stage("post_attn", "Add & norm", "layer_{layer}_post_attn", "add_norm",
                      "h = LayerNorm(x + w · attn)", inputs={"x": SECTION_INPUT, "sublayer": "attn_out"},
                      part="Attention",
                      breakdown=add_norm_breakdown(("layer_{layer}_input", "Layer input"),
                                                   ("layer_{layer}_attn_out", "Attention output"),
                                                   "layer_{layer}_attn", "layer_{layer}_post_attn")),
                stage("mlp_out", "MLP", "layer_{layer}_mlp_out", "row_vectors", "GELU(h · W_1) · W_2",
                      inputs={"from": "post_attn"}, part="MLP"),
                stage("output", "Add & norm", "layer_{layer}_output", "add_norm", "LayerNorm(h + w · mlp)",
                      inputs={"x": "post_attn", "sublayer": "mlp_out"}, part="MLP",
                      breakdown=add_norm_breakdown(("layer_{layer}_post_attn", "h"),
                                                   ("layer_{layer}_mlp_out", "MLP output"),
                                                   "layer_{layer}_mlp", "layer_{layer}_output")),
            ]},
            {"id": "final", "title": "Prediction", "role": "prediction", "per_layer": False, "stages": [
                stage("final", "Prediction", "final_probs", "class_probs", "softmax(decoder(output) / 0.8)",
                      inputs={"from": SECTION_INPUT}),
            ]},
        ],
    }


def build() -> ExportSpec:
    model, config = load_model(CHECKPOINT)
    module = TabPFNGraph(model, load_probes(model)).eval()

    rows_batch = {0: "rows", 1: "batch"}
    rows_batch_features = {0: "rows", 1: "batch", 2: "features"}
    dynamic_axes = {
        "x": rows_batch_features, "y": rows_batch,
        "preprocess_normalized": rows_batch_features, "preprocess_used_features": {0: "batch", 1: "features"},
        "preprocess_outliers_removed": rows_batch_features, "preprocess_output": rows_batch,
        "embedding": rows_batch,
    }
    readout_axes = {"logits": rows_batch, "probs": rows_batch, "pred": rows_batch, "accuracy": {0: "batch"}}
    for l in range(NUM_LAYERS):
        for h in ("attn_q", "attn_k", "attn_v", "attn_context"):
            dynamic_axes[f"layer_{l}_{h}"] = {0: "batch", 2: "rows"}
        for h in ("attn_scores", "attn_probs"):
            dynamic_axes[f"layer_{l}_{h}"] = {0: "batch", 2: "rows", 3: "rows"}
        for h in LAYER_HOOKS:
            if not h.startswith("attn_") or h in ATTN_ROW_HOOKS:
                dynamic_axes[f"layer_{l}_{h}"] = rows_batch
        for s, axes in readout_axes.items():
            dynamic_axes[f"layer_{l}_probe_{s}"] = axes
    for s, axes in readout_axes.items():
        dynamic_axes[f"final_{s}"] = axes

    return ExportSpec(
        name="tabpfn_v1",
        module=module,
        sample_inputs=sample_inputs(),
        output_names=OUTPUT_NAMES,
        dynamic_axes=dynamic_axes,
        metadata={
            "title": "TabPFN v1",
            "num_layers": NUM_LAYERS,
            "num_heads": config["nhead"],
            "head_dim": config["emsize"] // config["nhead"],
            "emsize": config["emsize"],
            "num_features": config["num_features"],
            "max_num_classes": config["max_num_classes"],
            "layer_weight_columns": list(WEIGHT_COLUMNS),
            "default_layer_weights": torch.ones(NUM_LAYERS, len(WEIGHT_COLUMNS)).tolist(),
            "preprocess_hooks": list(PREPROCESS_HOOKS),
            "layer_hooks": list(LAYER_HOOKS),
            "probe_layers": list(PROBE_LAYERS),
            "softmax_temperature": SOFTMAX_TEMPERATURE,
            "structure": structure(config["nhead"], config["num_features"], config["max_num_classes"]),
            "notes": {
                "x": "(rows, batch, features) raw features, train rows first, at most num_features "
                     "features (extra ones are dropped); NaN = missing",
                "y": "(rows, batch) class index as float; train rows feed the model, test rows only "
                     "feed the accuracy outputs (-1 = unknown label)",
                "train_size": "int64 scalar; every row attends only to rows < train_size",
                "num_classes": "int64 scalar; probabilities cover the first num_classes classes",
                "layer_weights": "(12, 4) residual weights, all ones = original model; "
                                 "h = norm1(x + w*attn_out), out = norm2(h + w*mlp_out), "
                                 "support columns apply to train rows, query columns to test rows",
                "preprocess_normalized": "(rows, batch, features) (x - mean) / std over the train rows, "
                                         "clipped to ±100",
                "preprocess_used_features": "(batch, features) bool, False for features with at most one "
                                            "unique train value, each NaN counting as its own (dropped)",
                "preprocess_outliers_removed": "(rows, batch, features) after soft-clipping values "
                                               "beyond 4 std of the train inliers",
                "preprocess_output": "(rows, batch, 100) model input: used features first, scaled by "
                                     "100 / number of used features, zero-padded",
                "attn_q / attn_k / attn_v": "(batch, heads, rows, head_dim) per-head projections",
                "attn_scores": "(batch, heads, rows, rows) q·kᵀ/sqrt(head_dim) for all pairs, before masking",
                "attn_probs": "(batch, heads, rows, rows) softmax of attn_scores over keys < train_size; "
                              "columns >= train_size are 0",
                "attn_context": "(batch, heads, rows, head_dim) attn_probs·attn_v, before out_proj",
                "attn_out": "out_proj of the heads' contexts concatenated",
                "attn_out / mlp_out": "sublayer output before the weight",
                "input": "(rows, batch, 512) the layer's input (embedding or the previous layer's output)",
                "attn_residual / mlp_residual": "(rows, batch, 512) x + w * sublayer output, before the norm",
                "*_norm_mean / *_norm_std": "(rows, batch, 1) LayerNorm mean and sqrt(var + eps) over the "
                                            "512 dims",
                "*_normalized": "(rows, batch, 512) (residual - mean) / std, before the norm's scale and shift",
                "post_attn": "residual after norm1",
                "*_logits": "(rows, batch, 10) all rows",
                "*_probs": "(rows, batch, 10) softmax(logits[..., :num_classes] / softmax_temperature), "
                           "0 for classes >= num_classes",
                "*_pred": "(rows, batch) int64 argmax of probs",
                "*_accuracy": "(batch,) accuracy of pred over the labelled test rows (NaN if none)",
            },
        },
    )
