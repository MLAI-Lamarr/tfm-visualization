"""TabPFN v1 exporter: the trimmed model plus forward hooks on its hook points, and the
per-layer probes applied to the captured layer outputs."""
import copy

import torch
from torch import nn

from tfm_tabpfn_v1 import WEIGHT_COLUMNS, TransformerModel, load_model, preprocess
from tfm_tabpfn_v1.loader import CHECKPOINT_NAME

from tfm_viz import WEIGHTS_DIR
from tfm_viz.data import sample_task
from tfm_viz.exporters.base import ExportSpec

CHECKPOINT = WEIGHTS_DIR / "tabpfn_v1" / CHECKPOINT_NAME
NUM_LAYERS = 12
# decoder_layer_k was trained on layer k's output. decoder_layer_12 is an untrained copy
# of the base decoder and is not used.
PROBE_LAYERS = range(NUM_LAYERS)
LAYER_HOOKS = ("attn_q", "attn_k", "attn_v", "attn_scores", "attn_probs", "attn_context",
               "attn_out", "post_attn", "mlp_out", "output")
SOFTMAX_TEMPERATURE = 0.8

OUTPUT_NAMES = (
    ["embedding"]
    + [f"layer_{l}_{h}" for l in range(NUM_LAYERS) for h in (*LAYER_HOOKS, "probe_logits")]
    + ["final_logits"]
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
    """Runs the real model and returns its logits together with every hooked intermediate."""

    def __init__(self, model: TransformerModel, probes: list[nn.Module]):
        super().__init__()
        self.model = model
        self.probes = nn.ModuleList(probes)
        self._captured: dict[str, torch.Tensor] = {}
        self._register(model.embedding, "embedding")
        for l, layer in enumerate(model.transformer_encoder.layers):
            for h in LAYER_HOOKS:
                self._register(getattr(layer, h), f"layer_{l}_{h}")

    def _register(self, module: nn.Module, name: str) -> None:
        def hook(_module, _inputs, output):
            self._captured[name] = output  # live tensor, so tracing records it

        module.register_forward_hook(hook)

    def forward(self, x, y, train_size, layer_weights):
        self._captured.clear()
        final_logits = self.model(x, y, train_size, layer_weights)
        outputs = dict(self._captured, final_logits=final_logits)
        for l, probe in zip(PROBE_LAYERS, self.probes):
            outputs[f"layer_{l}_probe_logits"] = probe(outputs[f"layer_{l}_output"])
        return tuple(outputs[name] for name in OUTPUT_NAMES)


def sample_inputs(rows: int = 64, train_size: int = 40, batch: int = 1, seed: int = 0,
                  dataset: str = "breast_cancer") -> dict[str, torch.Tensor]:
    """Preprocessed real-data inputs; each batch member is preprocessed on its own."""
    x_raw, y = sample_task(dataset, rows, batch, seed)
    x = torch.cat([preprocess(torch.from_numpy(x_raw[:, b:b + 1]), train_size) for b in range(batch)], dim=1)
    return {
        "x": x,
        "y": torch.from_numpy(y),
        "train_size": torch.tensor(train_size, dtype=torch.int64),
        "layer_weights": torch.ones(NUM_LAYERS, len(WEIGHT_COLUMNS)),
    }


def build() -> ExportSpec:
    model, config = load_model(CHECKPOINT)
    module = HookedTabPFN(model, load_probes(model)).eval()

    rows_batch = {0: "rows", 1: "batch"}
    dynamic_axes = {"x": rows_batch, "y": rows_batch, "embedding": rows_batch, "final_logits": rows_batch}
    for l in range(NUM_LAYERS):
        for h in ("attn_q", "attn_k", "attn_v", "attn_context"):
            dynamic_axes[f"layer_{l}_{h}"] = {0: "batch", 2: "rows"}
        for h in ("attn_scores", "attn_probs"):
            dynamic_axes[f"layer_{l}_{h}"] = {0: "batch", 2: "rows", 3: "rows"}
        for h in ("attn_out", "post_attn", "mlp_out", "output", "probe_logits"):
            dynamic_axes[f"layer_{l}_{h}"] = rows_batch

    return ExportSpec(
        name="tabpfn_v1",
        module=module,
        sample_inputs=sample_inputs(),
        output_names=OUTPUT_NAMES,
        dynamic_axes=dynamic_axes,
        metadata={
            "num_layers": NUM_LAYERS,
            "num_heads": config["nhead"],
            "head_dim": config["emsize"] // config["nhead"],
            "emsize": config["emsize"],
            "num_features": config["num_features"],
            "max_num_classes": config["max_num_classes"],
            "layer_weight_columns": list(WEIGHT_COLUMNS),
            "layer_hooks": list(LAYER_HOOKS),
            "probe_layers": list(PROBE_LAYERS),
            "softmax_temperature": SOFTMAX_TEMPERATURE,
            "notes": {
                "x": "(rows, batch, 100) preprocessed, train rows first, zero-padded",
                "y": "(rows, batch) class index as float; test rows ignored",
                "train_size": "int64 scalar; every row attends only to rows < train_size",
                "layer_weights": "(12, 4) residual weights, all ones = original model; "
                                 "h = norm1(x + w*attn_out), out = norm2(h + w*mlp_out), "
                                 "support columns apply to train rows, query columns to test rows",
                "attn_q / attn_k / attn_v": "(batch, heads, rows, head_dim) per-head projections",
                "attn_scores": "(batch, heads, rows, rows) q·kᵀ/sqrt(head_dim) for all pairs, before masking",
                "attn_probs": "(batch, heads, rows, rows) softmax of attn_scores over keys < train_size; "
                              "columns >= train_size are 0",
                "attn_context": "(batch, heads, rows, head_dim) attn_probs·attn_v, before out_proj",
                "attn_out": "out_proj of the heads' contexts concatenated",
                "attn_out / mlp_out": "sublayer output before the weight",
                "post_attn": "residual after norm1",
                "logits": "all rows; predictions: rows [train_size:], first num_classes logits, "
                          "divide by softmax_temperature, softmax",
            },
        },
    )
