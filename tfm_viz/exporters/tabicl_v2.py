"""TabICLv2 exporter: raw features -> preprocessing -> the trimmed model with hooks -> probes / logit lens
-> readout, in one ONNX graph. Outputs are declared once in HOOKS (name, hook point, axes, layout);
the structure spec names them. Measure the outputs per run first (scripts/output_size.py) and export
only what the page shows."""
import torch
from torch import nn

from tfm_tabicl_v2 import Preprocessor, load_model
from tfm_tabicl_v2.loader import CHECKPOINTS as FILES

from tfm_viz import WEIGHTS_DIR
from tfm_viz.data import sample_task
from tfm_viz.exporters.base import ExportSpec, Hook, HookCapture, dynamic_axes_from, take
from tfm_viz.exporters.readout import READOUT_SUFFIXES, readouts
from tfm_viz.structure import SECTION_INPUT, attention_stages, stage

# variant -> local checkpoint path; the registry has one entry per variant (tabicl_v2_classifier, tabicl_v2_regressor)
CHECKPOINTS = {variant: WEIGHTS_DIR / "tabicl_v2" / file for variant, (file, _) in FILES.items()}
NUM_LAYERS = 0  # TODO
NUM_HEADS = 0  # TODO
MAX_FEATURES = 0  # TODO: what the model takes, and what keeps a run's outputs affordable
MAX_CLASSES = 10
SOFTMAX_TEMPERATURE = 1.0  # TODO: upstream's

ROWS = ("rows", "batch", "dim")
HEADS = ("batch", "heads", "rows", "dim")
ATTENTION = ("batch", "heads", "rows", "rows")
# TODO: one Hook per output, e.g. Hook(f"layer_{l}_attn_q", f"layers.{l}.attn_q", HEADS),
# with permute=... when the model's layout differs from the axes (rows first for per-row tensors)
HOOKS: list[Hook] = []
READOUT_AXES = {"logits": ("rows", "batch", "classes"), "probs": ("rows", "batch", "classes"),
                "pred": ("rows", "batch"), "accuracy": ("batch",)}
PROBES: list[str] = []  # TODO: f"layer_{l}_probe" per layer with a probe / logit lens
OUTPUT_AXES = {
    **{h.name: h.axes for h in HOOKS},
    **{f"{p}_{s}": READOUT_AXES[s] for p in PROBES for s in ("logits", *READOUT_SUFFIXES)},
    "final_logits": READOUT_AXES["logits"], **{f"final_{s}": READOUT_AXES[s] for s in READOUT_SUFFIXES},
}
OUTPUT_NAMES = list(OUTPUT_AXES)
DYNAMIC = {"rows", "batch", "features"}


class Graph(nn.Module):
    """The exported graph: x (rows, batch, F), y (rows, batch), train_size, num_classes -> OUTPUT_NAMES."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.preprocessor = Preprocessor()
        self.hooks = HookCapture()
        modules = dict(model.named_modules()) | {f"preprocessor.{n}": m for n, m in self.preprocessor.named_modules()}
        for hook in HOOKS:
            self.hooks.register(modules[hook.module], hook.module)

    def forward(self, x, y, train_size, num_classes):
        logits = self.model(self.preprocessor(x, train_size), y, train_size)  # TODO: layouts
        captured = self.hooks.take()
        outputs = {h.name: take(captured[h.module], h) for h in HOOKS}
        outputs["final_logits"] = logits
        # TODO: outputs[f"{probe}_logits"] for every probe (trained probes or the model's own head)
        readouts(outputs, [*PROBES, "final"], y, train_size, num_classes, SOFTMAX_TEMPERATURE)
        return tuple(outputs[name] for name in OUTPUT_NAMES)


def sample_inputs(rows: int = 60, train_size: int = 50, batch: int = 1, seed: int = 0,
                  dataset: str = "iris") -> dict[str, torch.Tensor]:
    x_raw, y = sample_task(dataset, rows, batch, seed)
    return {"x": torch.from_numpy(x_raw), "y": torch.from_numpy(y),
            "train_size": torch.tensor(train_size, dtype=torch.int64),
            "num_classes": torch.tensor(int(y.max()) + 1, dtype=torch.int64)}


def structure() -> dict:
    """TODO: what the graph computes (tfm_viz/structure.py): sections in forward-pass order, each stage
    with its kind and inputs; breakdowns for the steps a stage hides. Examples: tabpfn_v1.structure()
    (post-norm, add_norm), kumo_tabular.structure() (pre-norm residual_add, cells, tokens)."""
    return {
        "inputs": {"x": "features", "y": "labels", "train_size": "train_size", "num_classes": "num_classes"},
        "limits": {"max_features": MAX_FEATURES, "max_classes": MAX_CLASSES},
        "final": {"probs": "final_probs", "pred": "final_pred", "accuracy": "final_accuracy"},
        # "logit_lens": {"section": "layer", "source": "trained" or "final_head",
        #                "probs": "layer_{layer}_probe_probs", "accuracy": "layer_{layer}_probe_accuracy"},
        # modules (MODULES): input -> compression (optional: a block that turns a row's cells into one
        # vector before the ICL layers) -> icl -> output; per-layer sections are titled "<name> layer"
        "modules": {"input": {"description": "TODO"}, "icl": {"description": "TODO"},
                    "output": {"description": "TODO"}},
        "sections": [
            {"id": "embedding", "title": "Embedding", "role": "embedding", "module": "input", "per_layer": False,
             "stages": [stage("embedding", "Embedding", "embedding", "row_vectors", "TODO",
                              inputs={"from": SECTION_INPUT})]},  # TODO: preprocessing section before it
            {"id": "layer", "title": "ICL layer", "role": "layer", "module": "icl", "per_layer": True,
             "layers": {"count": NUM_LAYERS, "heads": NUM_HEADS},
             "stages": [*attention_stages("layer_{layer}_attn")]},  # TODO: the rest of the layer
            {"id": "final", "title": "Prediction", "role": "prediction", "module": "output", "per_layer": False, "stages": [
                stage("final", "Prediction", "final_probs", "class_probs", "TODO", inputs={"from": SECTION_INPUT}),
            ]},
        ],
    }


def build() -> ExportSpec:
    module = Graph(load_model(CHECKPOINT)).eval()
    axes = {"x": ("rows", "batch", "features"), "y": ("rows", "batch"), **OUTPUT_AXES}
    return ExportSpec(
        name="tabicl_v2",
        module=module,
        sample_inputs=sample_inputs(),
        output_names=OUTPUT_NAMES,
        dynamic_axes=dynamic_axes_from(axes, DYNAMIC),
        metadata={"title": "TabICLv2", "softmax_temperature": SOFTMAX_TEMPERATURE, "output_axes": OUTPUT_AXES,
                  "structure": structure(), "notes": {}},
    )
