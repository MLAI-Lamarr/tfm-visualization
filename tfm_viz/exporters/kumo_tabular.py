"""Kumo Tabular (small classifier) exporter. The ONNX graph runs the whole pipeline on raw
features: preprocessing (ensemble member 0, no augmentation), the trimmed model with forward
hooks on its hook points, a raw logit lens (the model's own final norm + head applied to every
ICL layer's output; Kumo has no trained probes) and the classification readout.

Outputs follow the frontend's layouts (tfm_viz/structure.py KINDS): rows first for per-row
tensors, (batch, heads, rows, dim) for per-head ones. Only what the page shows is exported: the
graph has many more hook points (see tfm_kumo_tabular.layers), and the encoder's would make a run
several hundred MB (see HOOKS for what is left out).
"""
import torch
from torch import nn

from tfm_kumo_tabular import CONFIGS, KumoTabular, Preprocessor, load_model
from tfm_kumo_tabular.preprocessing import kept_index

from tfm_viz import WEIGHTS_DIR
from tfm_viz.data import sample_task
from tfm_viz.exporters.base import ExportSpec, Hook, HookCapture, dynamic_axes_from, take
from tfm_viz.exporters.readout import READOUT_SUFFIXES, readouts
from tfm_viz.explanations import explain
from tfm_viz.structure import MAX_FEATURES, SECTION_INPUT, attention_stages, stage

CHECKPOINT = WEIGHTS_DIR / "kumo_tabular" / "classifier.pt"
CONFIG = CONFIGS["small"]
ENCODER_LAYERS = CONFIG["num_embedding_layers"]
ENCODER_HEADS = CONFIG["num_embedding_heads"]
ICL_LAYERS = CONFIG["num_icl_layers"]
ICL_HEADS = CONFIG["num_icl_heads"]
READOUT_TOKENS = CONFIG["num_readout_tokens"]
MAX_CLASSES = 10
SOFTMAX_TEMPERATURE = 1.0  # upstream's Softmax() default


ROWS = ("rows", "batch", "dim")
B_R = (1, 0, 2)  # (batch, rows, ...) -> (rows, batch, ...)
B_R4 = (1, 0, 2, 3)
B_C_R = (2, 0, 1, 3)  # (batch, cells, rows, dim) -> (rows, batch, cells, dim)


def encoder_hooks(e: int) -> list[Hook]:
    """Encoder layer e. Left out: the inducing-point side's stream (its pre-norms, projections,
    residuals, MLP), the column blocks' projections before the norm and their scores, the row
    block's plain projections, pre-norms and context, every MLP hidden layer."""
    last = e == ENCODER_LAYERS - 1
    queries = "readout_tokens" if last else "tokens"  # the last row block only updates the readouts
    col, ind, out, row = (f"row_embedding.col_blocks.{e}", f"row_embedding.col_blocks.{e}.inducing_block",
                          f"row_embedding.col_blocks.{e}.output_block", f"row_embedding.row_blocks.{e}")
    p = f"encoder_{e}"
    cell_heads = ("batch", "features", "heads", "rows", "dim")
    point_heads = ("batch", "features", "heads", "points", "dim")
    return [
        Hook(f"{p}_col_input", f"row_embedding.col_input.{e}", ("rows", "batch", "features", "dim"), B_C_R),
        Hook(f"{p}_col_inducing_q", f"{ind}.attn.q", point_heads),
        Hook(f"{p}_col_inducing_k", f"{ind}.attn.k", cell_heads),
        Hook(f"{p}_col_inducing_v", f"{ind}.attn.v", cell_heads),
        Hook(f"{p}_col_inducing_probs", f"{ind}.attn.probs", ("batch", "features", "heads", "points", "rows")),
        Hook(f"{p}_col_induced", f"{ind}.output", ("batch", "features", "points", "dim")),
        Hook(f"{p}_col_q", f"{out}.attn.q", cell_heads),
        Hook(f"{p}_col_k", f"{out}.attn.k", point_heads),
        Hook(f"{p}_col_v", f"{out}.attn.v", point_heads),
        Hook(f"{p}_col_probs", f"{out}.attn.probs", ("batch", "features", "heads", "rows", "points")),
        Hook(f"{p}_col_attn_out", f"{out}.attn.out", ("rows", "batch", "features", "dim"), B_C_R),
        Hook(f"{p}_col_attn_residual", f"{out}.attn_residual", ("rows", "batch", "features", "dim"), B_C_R),
        Hook(f"{p}_col_mlp_out", f"{out}.mlp_out", ("rows", "batch", "features", "dim"), B_C_R),
        Hook(f"{p}_col_output", f"row_embedding.col_output.{e}", ("rows", "batch", "features", "dim"), B_C_R),
        Hook(f"{p}_row_input", f"row_embedding.row_input.{e}", ("rows", "batch", "tokens", "dim"), B_R4),
        Hook(f"{p}_row_q_rope", f"{row}.attn.q_rope", ("rows", "batch", "heads", queries, "dim"), (1, 0, 2, 3, 4)),
        Hook(f"{p}_row_q_scale", f"{row}.attn.q_scale", ("batch", "heads"), reshape="heads"),
        Hook(f"{p}_row_q_gate", f"{row}.attn.q_gate", ("rows", "batch", "heads", queries, "dim"), (1, 0, 2, 3, 4)),
        Hook(f"{p}_row_q", f"{row}.attn.q", ("rows", "batch", "heads", queries, "dim"), (1, 0, 2, 3, 4)),
        Hook(f"{p}_row_k_rope", f"{row}.attn.k_rope", ("rows", "batch", "heads", "tokens", "dim"), (1, 0, 2, 3, 4)),
        Hook(f"{p}_row_k", f"{row}.attn.k", ("rows", "batch", "heads", "tokens", "dim"), (1, 0, 2, 3, 4)),
        Hook(f"{p}_row_v", f"{row}.attn.v", ("rows", "batch", "heads", "tokens", "dim"), (1, 0, 2, 3, 4)),
        Hook(f"{p}_row_probs", f"{row}.attn.probs", ("rows", "batch", "heads", queries, "tokens"), (1, 0, 2, 3, 4)),
        Hook(f"{p}_row_attn_out", f"{row}.attn.out", ("rows", "batch", queries, "dim"), B_R4),
        Hook(f"{p}_row_attn_residual", f"{row}.attn_residual", ("rows", "batch", queries, "dim"), B_R4),
        Hook(f"{p}_row_mlp_out", f"{row}.mlp_out", ("rows", "batch", queries, "dim"), B_R4),
        Hook(f"{p}_row_output", f"row_embedding.row_output.{e}", ("rows", "batch", queries, "dim"), B_R4),
    ]


def icl_hooks(l: int) -> list[Hook]:
    """ICL layer l: everything but the MLP hidden layer."""
    m, heads = f"icl_block.layers.{l}", ("batch", "heads", "rows", "dim")
    return [
        Hook(f"layer_{l}_input", f"{m}.input", ROWS, B_R),
        Hook(f"layer_{l}_query_in", f"{m}.query_in", ROWS, B_R),
        Hook(f"layer_{l}_key_value_in", f"{m}.key_value_in", ROWS, B_R),
        Hook(f"layer_{l}_attn_q_proj", f"{m}.attn.q_proj", heads),
        Hook(f"layer_{l}_attn_q_norm", f"{m}.attn.q_norm", heads),
        Hook(f"layer_{l}_attn_q_scale", f"{m}.attn.q_scale", ("batch", "heads"), reshape="heads"),
        Hook(f"layer_{l}_attn_q", f"{m}.attn.q", heads),
        Hook(f"layer_{l}_attn_k_proj", f"{m}.attn.k_proj", heads),
        Hook(f"layer_{l}_attn_k", f"{m}.attn.k", heads),
        Hook(f"layer_{l}_attn_v", f"{m}.attn.v", heads),
        Hook(f"layer_{l}_attn_scores", f"{m}.attn.scores", ("batch", "heads", "rows", "rows")),
        Hook(f"layer_{l}_attn_probs", f"{m}.attn.probs", ("batch", "heads", "rows", "rows")),
        Hook(f"layer_{l}_attn_context", f"{m}.attn.context", heads),
        Hook(f"layer_{l}_attn_out", f"{m}.attn.out", ROWS, B_R),
        Hook(f"layer_{l}_attn_residual", f"{m}.attn_residual", ROWS, B_R),
        Hook(f"layer_{l}_mlp_norm", f"{m}.mlp_norm", ROWS, B_R),
        Hook(f"layer_{l}_mlp_out", f"{m}.mlp_out", ROWS, B_R),
        Hook(f"layer_{l}_output", f"{m}.output", ROWS, B_R),
    ]


ROW_F = ("rows", "batch", "features")
HOOKS: list[Hook] = [
    Hook("preprocess_used_features", "preprocessor.used_features", ("batch", "features")),
    Hook("preprocess_standardized", "preprocessor.standardized", ROW_F, B_R),
    Hook("preprocess_clipped", "preprocessor.clipped", ROW_F, B_R),
    Hook("preprocess_sigma_clipped", "preprocessor.sigma_clipped", ROW_F, B_R),
    Hook("preprocess_output", "preprocessor.output", ROW_F, B_R),
    Hook("embedding_cell_tokens", "row_embedding.cell_embedding.output", ("rows", "batch", "features", "dim"), B_R4),
    Hook("embedding_cells", "row_embedding.cells", ("rows", "batch", "features", "dim"), B_R4),
    *(h for e in range(ENCODER_LAYERS) for h in encoder_hooks(e)),
    Hook("row_embedding", "row_embedding.output", ROWS, B_R),
    Hook("icl_input", "icl_block.input", ROWS, B_R),
    *(h for l in range(ICL_LAYERS) for h in icl_hooks(l)),
    Hook("final_logits", "icl_block.logits", ("rows", "batch", "classes"), B_R),
]
# Computed next to the hooks: the valid column count and each cell's original features
EXTRA_OUTPUTS = {
    "preprocess_num_columns": ("batch",),
    "embedding_cell_features": ("batch", "features", "group"),
    # the column attention's rollout through the inducing points (structure kind induced_attention)
    **{f"encoder_{e}_col_attention": ("batch", "features", "rows", "rows") for e in range(ENCODER_LAYERS)},
}
READOUT_AXES = {"logits": ("rows", "batch", "classes"), "probs": ("rows", "batch", "classes"),
                "pred": ("rows", "batch"), "accuracy": ("batch",)}
PROBES = [f"layer_{l}_probe" for l in range(ICL_LAYERS)]
OUTPUT_AXES = {
    **{h.name: h.axes for h in HOOKS}, **EXTRA_OUTPUTS,
    **{f"{p}_{s}": READOUT_AXES[s] for p in PROBES for s in ("logits", *READOUT_SUFFIXES)},
    **{f"final_{s}": READOUT_AXES[s] for s in READOUT_SUFFIXES},
}
OUTPUT_NAMES = list(OUTPUT_AXES)
DYNAMIC = {"rows", "batch", "features", "tokens"}


def induced_attention(to_points: torch.Tensor, from_points: torch.Tensor) -> torch.Tensor:
    """How much each row reads from each train row through a cell's inducing points: the
    head-averaged rows <- points map times the head-averaged points <- rows map (attention rollout).
    The heads are averaged before the product because W_O and the inducing block's MLP mix them
    between the two steps. to_points (B, C, H, M, R), from_points (B, C, H, R, M) -> (B, C, R, R);
    rows sum to 1, columns of test rows are 0 (no inducing point attends to them)."""
    return from_points.mean(dim=2) @ to_points.mean(dim=2)


class KumoGraph(nn.Module):
    """The exported graph: raw x (rows, batch, F), y (rows, batch), train_size, num_classes ->
    preprocessing -> model -> logit lens and readouts, in OUTPUT_NAMES order."""

    def __init__(self, model: KumoTabular):
        super().__init__()
        self.model = model
        self.preprocessor = Preprocessor()
        self.hooks = HookCapture()
        modules = dict(model.named_modules()) | {f"preprocessor.{n}": m for n, m in self.preprocessor.named_modules()}
        for hook in HOOKS:
            self.hooks.register(modules[hook.module], hook.module)

    def forward(self, x, y, train_size, num_classes):
        x_b, y_b = x.permute(1, 0, 2), y.T
        x_model, num_columns = self.preprocessor(x_b, train_size)
        self.model(x_model, y_b, train_size, num_columns)
        captured = self.hooks.take()
        outputs = {h.name: take(captured[h.module], h) for h in HOOKS}

        group = self.model.row_embedding.cell_embedding.group_index(num_columns, x_model.shape[-1])  # (B, C, G)
        source = kept_index(outputs["preprocess_used_features"])  # (B, F) original index of kept column j
        features = source.gather(1, group.flatten(1)).unflatten(1, group.shape[1:])
        valid = torch.arange(group.shape[1], device=x.device)[None, :, None] < num_columns[:, None, None]
        outputs["preprocess_num_columns"] = num_columns
        outputs["embedding_cell_features"] = torch.where(valid, features, -1)
        for e in range(ENCODER_LAYERS):
            outputs[f"encoder_{e}_col_attention"] = induced_attention(
                outputs[f"encoder_{e}_col_inducing_probs"], outputs[f"encoder_{e}_col_probs"])

        decode = self.model.icl_block.decode
        for l, probe in enumerate(PROBES):
            outputs[f"{probe}_logits"] = decode(captured[f"icl_block.layers.{l}.output"]).permute(B_R)
        readouts(outputs, [*PROBES, "final"], y, train_size, num_classes, SOFTMAX_TEMPERATURE)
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
    }


def structure() -> dict:
    """The structure spec (see tfm_viz/structure.py): the stages of the forward pass, in order."""
    col, row = "Column attention", "Row attention"
    enc = "encoder_{layer}"
    return {
        "task": "classification",
        "inputs": {"x": "features", "y": "labels", "train_size": "train_size", "num_classes": "num_classes"},
        "limits": {"max_features": MAX_FEATURES, "max_classes": MAX_CLASSES},
        "final": {"probs": "final_probs", "pred": "final_pred", "accuracy": "final_accuracy"},
        "logit_lens": {"section": "layer", "source": "final_head",
                       "accuracy": "layer_{layer}_probe_accuracy", "probs": "layer_{layer}_probe_probs"},
        "cells": {"section": "encoder", "features": "embedding_cell_features", "count": "preprocess_num_columns"},
        "modules": {
            "input": {"description": "Standardizes the raw features with train statistics and embeds every "
                                     "group of 3 features as one 128-d cell, plus the label on train rows."},
            "compression": {"description": "4 encoder layers attend over the rows per cell (column attention, "
                                           "through inducing points) and over a row's cells (row attention); "
                                           "the 4 readout tokens become one 512-d row vector."},
            "icl": {"description": "12 pre-norm transformer layers over the row vectors: every row attends to "
                                   "the train rows only, so test rows learn from the labelled examples in context."},
            "output": {"description": "The final norm and head turn each test row's vector into class probabilities."},
        },
        "sections": [
            {"id": "preprocess", "title": "Preprocessing", "role": "preprocessing", "module": "input", "per_layer": False, "stages": [
                stage("used_features", "Drop constant features", "preprocess_used_features", "feature_mask",
                      r"\text{keep } x_j \text{ if some train } x_{ij} \neq x_{1j}", inputs={"from": SECTION_INPUT}),
                stage("standardized", "Standardize", "preprocess_standardized", "row_vectors",
                      r"\frac{x - \mu_{\text{train}}}{\sigma_{\text{train}} + 10^{-6}}", inputs={"from": SECTION_INPUT}),
                stage("clipped", "Clip", "preprocess_clipped", "row_vectors", r"\operatorname{clip}(x, -100, 100)",
                      inputs={"from": "standardized"}),
                stage("sigma_clipped", "Soft-clip outliers", "preprocess_sigma_clipped", "row_vectors",
                      r"\operatorname{clip}\big(x,\ \mu \pm (4\sigma + \log(1 + |x|))\big),\ \mu, \sigma \text{ of the train inliers}",
                      inputs={"from": "clipped"}),
                stage("model_input", "Model input", "preprocess_output", "row_vectors",
                      r"[\,x_{\text{kept}},\ 0\,]", inputs={"from": "sigma_clipped"}),
            ]},
            {"id": "cells", "title": "Cell embedding", "role": "embedding", "module": "input", "per_layer": False, "stages": [
                stage("cell_tokens", "Cell tokens", "embedding_cell_tokens", "cell_vectors",
                      r"\sum_g W \left[\sin(x_g f_g), \cos(x_g f_g)\right] + b + W_{\text{nan}}\, m_g,\ \ x_g = \bar{x}_{\text{train}} \text{ where missing}",
                      inputs={"from": SECTION_INPUT}),
                stage("cells", "+ Label", "embedding_cells", "cell_vectors", r"+\ y W_y \quad (\text{train rows})",
                      inputs={"from": "cell_tokens"}),
            ]},
            {"id": "encoder", "title": "Compression layer", "role": "layer", "module": "compression", "per_layer": True,
             "layers": {"count": ENCODER_LAYERS, "heads": ENCODER_HEADS}, "tokens": {"readout": READOUT_TOKENS},
             "stages": [
                 stage("cells_in", "Cells", f"{enc}_col_input", "cell_vectors", r"x_{\text{cells}}",
                       inputs={"from": SECTION_INPUT}, part=col),
                 stage("inducing", "Inducing points ← rows", f"{enc}_col_inducing_probs", "point_row_attention",
                       r"\operatorname{softmax}_{\text{train rows}}\left(\frac{\tilde{q}_I \tilde{k}^\top}{\sqrt{d}}\right)", inputs={"from": "cells_in"}, part=col,
                       breakdown=[
                           stage("q", "Query (inducing points)", f"{enc}_col_inducing_q", "point_head_vectors",
                                 r"\tilde{q} = \operatorname{RMSNorm}(\operatorname{RMSNorm}(I)\, W_Q) \cdot a_h \log n_{\text{train}}"),
                           stage("k", "Key (rows)", f"{enc}_col_inducing_k", "cell_head_vectors",
                                 r"\tilde{k} = \operatorname{RMSNorm}(\operatorname{RMSNorm}(x)\, W_K)"),
                           stage("v", "Value (rows)", f"{enc}_col_inducing_v", "cell_head_vectors",
                                 r"v = \operatorname{RMSNorm}(x)\, W_V"),
                           stage("induced", "Updated inducing points", f"{enc}_col_induced", "point_vectors",
                                 r"H = I + \operatorname{attn},\ \text{then } H + \operatorname{MLP}(H)"),
                       ]),
                 stage("col_probs", "Rows ← inducing points", f"{enc}_col_probs", "row_point_attention",
                       r"\operatorname{softmax}_{\text{points}}\left(\frac{\tilde{q} \tilde{k}_H^\top}{\sqrt{d}}\right)", inputs={"from": "inducing"}, part=col,
                       breakdown=[
                           stage("q", "Query (rows)", f"{enc}_col_q", "cell_head_vectors",
                                 r"\tilde{q} = \operatorname{RMSNorm}(\operatorname{RMSNorm}(x)\, W_Q)"),
                           stage("k", "Key (inducing points)", f"{enc}_col_k", "point_head_vectors",
                                 r"\tilde{k} = \operatorname{RMSNorm}(\operatorname{RMSNorm}(H)\, W_K)"),
                           stage("v", "Value (inducing points)", f"{enc}_col_v", "point_head_vectors",
                                 r"v = \operatorname{RMSNorm}(H)\, W_V"),
                       ]),
                 stage("col_attention", "Column attention", f"{enc}_col_attention", "induced_attention",
                       r"\bar{P}_{\text{rows} \leftarrow \text{points}}\ \bar{P}_{\text{points} \leftarrow \text{rows}},\ \ \bar{P} = \operatorname{mean}_h P_h",
                       inputs={"to_points": "inducing", "from_points": "col_probs"}, part=col),
                 stage("col_attn_out", "Attention output", f"{enc}_col_attn_out", "cell_vectors",
                       r"\operatorname{concat}(\text{heads})\, W_O", inputs={"from": "col_probs"}, part=col),
                 stage("col_residual", "Add", f"{enc}_col_attn_residual", "residual_add", r"h = x + \operatorname{attn}(x)",
                       inputs={"x": "cells_in", "sublayer": "col_attn_out"}, part=col),
                 stage("col_mlp", "MLP", f"{enc}_col_mlp_out", "cell_vectors", r"\operatorname{GELU}(\operatorname{RMSNorm}(h)\, W_1)\, W_2",
                       inputs={"from": "col_residual"}, part=col),
                 stage("col_output", "Add", f"{enc}_col_output", "residual_add", r"h + \operatorname{MLP}(h)",
                       inputs={"x": "col_residual", "sublayer": "col_mlp"}, part=col),
                 stage("tokens", "Tokens", f"{enc}_row_input", "token_vectors", r"[\,\text{readout}_1, \dots, \text{readout}_4,\ \text{cells}\,]",
                       inputs={"from": "col_output"}, part=row),
                 stage("row_probs", "Token attention", f"{enc}_row_probs", "token_attention",
                       r"\operatorname{softmax}_{\text{tokens of the row}}\left(\frac{\tilde{q} \tilde{k}^\top}{\sqrt{d}}\right)", inputs={"from": "tokens"}, part=row,
                       breakdown=[
                           stage("q_rope", "Query + RoPE", f"{enc}_row_q_rope", "token_head_vectors",
                                 r"\operatorname{RoPE}(\operatorname{RMSNorm}(x)\, W_Q),\ \text{position} = \text{token index}"),
                           stage("q_scale", "Length scale", f"{enc}_row_q_scale", "head_scalars",
                                 r"a_h \log n_{\text{tokens}}"),
                           stage("q_gate", "Gate", f"{enc}_row_q_gate", "token_head_vectors", r"1 + \tanh(g(q))"),
                           stage("q", "Query", f"{enc}_row_q", "token_head_vectors",
                                 r"\tilde{q} = \operatorname{RMSNorm}(q) \cdot a_h \log n \cdot (1 + \tanh(g(q)))"),
                           stage("k_rope", "Key + RoPE", f"{enc}_row_k_rope", "token_head_vectors",
                                 r"\operatorname{RoPE}(\operatorname{RMSNorm}(x)\, W_K)"),
                           stage("k", "Key", f"{enc}_row_k", "token_head_vectors", r"\tilde{k} = \operatorname{RMSNorm}(k)"),
                           stage("v", "Value", f"{enc}_row_v", "token_head_vectors", r"v = \operatorname{RMSNorm}(x)\, W_V"),
                       ]),
                 stage("row_attn_out", "Attention output", f"{enc}_row_attn_out", "token_vectors",
                       r"\operatorname{concat}(\text{heads})\, W_O", inputs={"from": "row_probs"}, part=row),
                 stage("row_residual", "Add", f"{enc}_row_attn_residual", "residual_add", r"h = x + \operatorname{attn}(x)",
                       inputs={"x": "tokens", "sublayer": "row_attn_out"}, part=row),
                 stage("row_mlp", "MLP", f"{enc}_row_mlp_out", "token_vectors", r"\operatorname{GELU}(\operatorname{RMSNorm}(h)\, W_1)\, W_2",
                       inputs={"from": "row_residual"}, part=row),
                 stage("row_output", "Add", f"{enc}_row_output", "residual_add", r"h + \operatorname{MLP}(h)",
                       inputs={"x": "row_residual", "sublayer": "row_mlp"}, part=row),
             ]},
            {"id": "rows", "title": "Row embedding", "role": "embedding", "module": "compression", "per_layer": False, "stages": [
                stage("row_vector", "Row vector", "row_embedding", "row_vectors",
                      r"\operatorname{concat}_{t=1}^{4} \operatorname{RMSNorm}(\text{readout}_t)", inputs={"from": SECTION_INPUT}),
                stage("icl_input", "+ Label", "icl_input", "row_vectors", r"+\ y W_y \quad (\text{train rows})",
                      inputs={"from": "row_vector"}),
            ]},
            {"id": "layer", "title": "ICL layer", "role": "layer", "module": "icl", "per_layer": True,
             "layers": {"count": ICL_LAYERS, "heads": ICL_HEADS}, "stages": [
                 *attention_stages(
                     "layer_{layer}_attn", q=r"\tilde{Q} = \operatorname{RMSNorm}(\operatorname{RMSNorm}(x)\, W_Q) \cdot a_h \log n_{\text{train}}",
                     k=r"\tilde{K} = \operatorname{RMSNorm}(\operatorname{RMSNorm}(x)\, W_K)", v=r"V = \operatorname{RMSNorm}(x)\, W_V", scores=r"S = \frac{\tilde{Q} \tilde{K}^\top}{\sqrt{d}}",
                     breakdowns={
                         "q": [stage("query_in", "Query norm", "layer_{layer}_query_in", "row_vectors", r"\operatorname{RMSNorm}(x)"),
                               stage("q_proj", "Projection", "layer_{layer}_attn_q_proj", "head_vectors", r"\cdot\, W_Q"),
                               stage("q_norm", "Head norm", "layer_{layer}_attn_q_norm", "head_vectors", r"\operatorname{RMSNorm}(\cdot)"),
                               stage("q_scale", "Length scale", "layer_{layer}_attn_q_scale", "head_scalars",
                                     r"a_h \log n_{\text{train}}"),
                               stage("q", "Query", "layer_{layer}_attn_q", "query", r"\tilde{Q}")],
                         "k": [stage("key_value_in", "Key/value norm", "layer_{layer}_key_value_in", "row_vectors",
                                     r"\operatorname{RMSNorm}(x)"),
                               stage("k_proj", "Projection", "layer_{layer}_attn_k_proj", "head_vectors", r"\cdot\, W_K"),
                               stage("k", "Key", "layer_{layer}_attn_k", "key", r"\tilde{K} = \operatorname{RMSNorm}(\cdot)")],
                         "v": [stage("key_value_in", "Key/value norm", "layer_{layer}_key_value_in", "row_vectors",
                                     r"\operatorname{RMSNorm}(x)"),
                               stage("v", "Value", "layer_{layer}_attn_v", "value", r"\cdot\, W_V")],
                     }),
                 stage("attn_residual", "Add", "layer_{layer}_attn_residual", "residual_add", r"h = x + \operatorname{attn}(x)",
                       inputs={"x": SECTION_INPUT, "sublayer": "attn_out"}, part="Attention"),
                 stage("mlp_out", "MLP", "layer_{layer}_mlp_out", "row_vectors", r"\operatorname{GELU}(\operatorname{RMSNorm}(h)\, W_1)\, W_2",
                       inputs={"from": "attn_residual"}, part="MLP", breakdown=[
                           stage("mlp_norm", "Norm", "layer_{layer}_mlp_norm", "row_vectors", r"\operatorname{RMSNorm}(h)"),
                           stage("mlp_out", "MLP output", "layer_{layer}_mlp_out", "row_vectors",
                                 r"\operatorname{GELU}(\cdot\, W_1)\, W_2"),
                       ]),
                 stage("output", "Add", "layer_{layer}_output", "residual_add", r"h + \operatorname{MLP}(h)",
                       inputs={"x": "attn_residual", "sublayer": "mlp_out"}, part="MLP"),
             ]},
            {"id": "final", "title": "Prediction", "role": "prediction", "module": "output", "per_layer": False, "stages": [
                stage("final", "Prediction", "final_probs", "class_probs", r"\operatorname{softmax}(\operatorname{head}(\operatorname{RMSNorm}(x)))",
                      inputs={"from": SECTION_INPUT}),
            ]},
        ],
    }


def build() -> ExportSpec:
    module = KumoGraph(load_model(CHECKPOINT)).eval()
    axes = {"x": ("rows", "batch", "features"), "y": ("rows", "batch"), **OUTPUT_AXES}
    dynamic_axes = dynamic_axes_from(axes, DYNAMIC)
    return ExportSpec(
        name="kumo_tabular",
        module=module,
        sample_inputs=sample_inputs(),
        output_names=OUTPUT_NAMES,
        dynamic_axes=dynamic_axes,
        metadata={
            "title": "Kumo Tabular (small)",
            "size": "small",
            "config": CONFIG,
            "softmax_temperature": SOFTMAX_TEMPERATURE,
            "output_axes": OUTPUT_AXES,
            "structure": explain(structure(), "kumo_tabular"),
            "notes": {
                "x": "(rows, batch, features) raw features, train rows first, at most 12 features; NaN = missing",
                "y": "(rows, batch) class index as float; train rows feed the model, test rows only feed the "
                     "accuracy outputs (-1 = unknown label)",
                "train_size": "int64 scalar; every row attends only to rows < train_size",
                "num_classes": "int64 scalar; probabilities cover the first num_classes classes",
                "preprocess_*": "ensemble member 0 of upstream's default recipe without augmentation, fitted "
                                "on the train rows; preprocess_output has the kept features first, 0 after",
                "preprocess_num_columns": "(batch,) int64 number of kept features = valid cells",
                "embedding_cell_features": "(batch, cells, 3) int64 original feature index of each cell's group "
                                           "members (features c, c+1, c+3 of the kept ones, circular); -1 for "
                                           "cells past preprocess_num_columns",
                "encoder_{e}_col_*": "column attention per cell: 128 inducing points attend to the train rows "
                                     "(col_inducing_*), then every row attends to the updated points (col_*)",
                "encoder_{e}_col_attention": "(batch, cells, rows, rows) attention rollout through the inducing "
                                             "points: mean over heads of col_probs times mean over heads of "
                                             "col_inducing_probs; how much each row reads from each train row "
                                             "(an approximation: W_O and the MLP mix heads in between)",
                "encoder_{e}_row_*": "row attention over [4 readout tokens, cells] of each row; the last layer "
                                     "updates only the readout tokens",
                "*_q_scale": "(batch, heads) the query's length scale a_h · log(valid keys)",
                "layer_{l}_attn_probs": "(batch, heads, rows, rows) softmax over keys < train_size; "
                                        "columns >= train_size are 0",
                "layer_{l}_probe_*": "raw logit lens: the final RMSNorm + head applied to layer l's output "
                                     "(untrained; layer 11's equals final)",
                "*_probs": "softmax(logits[..., :num_classes]), 0 for classes >= num_classes",
            },
        },
    )
