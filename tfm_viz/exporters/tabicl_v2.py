"""TabICLv2 exporter, classifier and regressor (two REGISTRY entries, CLASSIFIER and REGRESSOR). The ONNX
graph runs the whole pipeline on raw features: preprocessing (one ensemble member: normalization "none",
no shuffles), for the regressor the target standardization, the trimmed model with forward hooks on its
hook points, a raw logit lens (the model's own final LayerNorm + decoder applied to every ICL layer's
output; TabICLv2 has no trained probes) and the readout (classification: probabilities at upstream's
temperature 0.9; regression: sorted quantiles in target units, mean, median, 10-90% interval, R², RMSE).

Outputs follow the frontend's layouts (tfm_viz/structure.py KINDS): rows first for per-row tensors,
(batch, heads, rows, dim) for per-head ones. Only what the page shows is exported (see the hook lists
for what is left out).
"""
import torch
from torch import nn

from tfm_tabicl_v2 import Preprocessor, TargetScaler, load_model
from tfm_tabicl_v2.loader import CHECKPOINTS as FILES
from tfm_tabicl_v2.model import V2_CONFIG
from tfm_tabicl_v2.preprocessing import kept_index

from tfm_viz import WEIGHTS_DIR
from tfm_viz.data import sample_task
from tfm_viz.exporters.base import ExportSpec, Hook, HookCapture, dynamic_axes_from, take
from tfm_viz.exporters.readout import INTERVAL, READOUT_SUFFIXES, REGRESSION_SUFFIXES, readouts, regression_readout
from tfm_viz.structure import MAX_FEATURES, SECTION_INPUT, attention_stages, stage

# variant -> local checkpoint path
CHECKPOINTS = {variant: WEIGHTS_DIR / "tabicl_v2" / file for variant, (file, _) in FILES.items()}
COL_BLOCKS = V2_CONFIG["col_num_blocks"]
COL_HEADS = V2_CONFIG["col_nhead"]
ROW_BLOCKS = V2_CONFIG["row_num_blocks"]
ROW_HEADS = V2_CONFIG["row_nhead"]
NUM_CLS = V2_CONFIG["row_num_cls"]
ICL_LAYERS = V2_CONFIG["icl_num_blocks"]
ICL_HEADS = V2_CONFIG["icl_nhead"]
NUM_QUANTILES = V2_CONFIG["num_quantiles"]
MAX_CLASSES = 10
SOFTMAX_TEMPERATURE = 0.9  # upstream's TabICLClassifier default
# ONNX vs torch (tests/test_tabicl_v2.py, export_onnx.py --check): float32 drift through the pre-norm stream
# reaches 2.2e-4 on late attention scores of magnitude ~7 (probabilities agree to ~5e-6), as for Kumo Tabular
ONNX_TOLERANCE = (3e-4, 3e-5)

ROWS = ("rows", "batch", "dim")
ROW_F = ("rows", "batch", "features")
CELLS = ("rows", "batch", "features", "dim")
B_R = (1, 0, 2)  # (batch, rows, ...) -> (rows, batch, ...)
B_R4 = (1, 0, 2, 3)
B_R5 = (1, 0, 2, 3, 4)
B_C_R = (2, 0, 1, 3)  # (batch, cells, rows, dim) -> (rows, batch, cells, dim)


def column_hooks(b: int) -> list[Hook]:
    """Column-embedding block b (an ISAB per cell). Left out: the inducing-point side's stream (its norms,
    residual, MLP), the output step's projections before the heads split, every MLP hidden layer."""
    m, p = f"col_embedder.tf_col.blocks.{b}", f"columns_{b}"
    ind, out = f"{m}.multihead_attn1", f"{m}.multihead_attn2"
    cell_heads = ("batch", "features", "heads", "rows", "dim")
    point_heads = ("batch", "features", "heads", "points", "dim")
    return [
        Hook(f"{p}_input", f"{m}.input", CELLS, B_C_R),
        Hook(f"{p}_inducing_q_proj", f"{ind}.attn.q_proj", point_heads),
        Hook(f"{p}_inducing_q_base", f"{ind}.attn.q_base", ("batch", "heads", "dim"), reshape="head_channels"),
        Hook(f"{p}_inducing_q_mod", f"{ind}.attn.q_mod", point_heads),
        Hook(f"{p}_inducing_q", f"{ind}.attn.q", point_heads),
        Hook(f"{p}_inducing_k", f"{ind}.attn.k", cell_heads),
        Hook(f"{p}_inducing_v", f"{ind}.attn.v", cell_heads),
        Hook(f"{p}_inducing_probs", f"{ind}.attn.probs", ("batch", "features", "heads", "points", "rows")),
        Hook(f"{p}_induced", f"{m}.induced", ("batch", "features", "points", "dim")),
        Hook(f"{p}_q", f"{out}.attn.q", cell_heads),
        Hook(f"{p}_k", f"{out}.attn.k", point_heads),
        Hook(f"{p}_v", f"{out}.attn.v", point_heads),
        Hook(f"{p}_probs", f"{out}.attn.probs", ("batch", "features", "heads", "rows", "points")),
        Hook(f"{p}_attn_out", f"{out}.attn.out", CELLS, B_C_R),
        Hook(f"{p}_attn_residual", f"{out}.attn_residual", CELLS, B_C_R),
        Hook(f"{p}_mlp_out", f"{out}.mlp_out", CELLS, B_C_R),
        Hook(f"{p}_output", f"{m}.output", CELLS, B_C_R),
    ]


def row_hooks(b: int) -> list[Hook]:
    """Row-interaction block b over [4 CLS, cells]; the last block's queries are the CLS tokens only.
    Left out: the pre-norms, the context, the MLP hidden layer."""
    m, p = f"row_interactor.tf_row.blocks.{b}", f"rows_{b}"
    queries = "readout_tokens" if b == ROW_BLOCKS - 1 else "tokens"
    token_heads = ("rows", "batch", "heads", "tokens", "dim")
    query_heads = ("rows", "batch", "heads", queries, "dim")
    return [
        Hook(f"{p}_input", f"{m}.input", ("rows", "batch", "tokens", "dim"), B_R4),
        Hook(f"{p}_q_proj", f"{m}.attn.q_proj", query_heads, B_R5),
        Hook(f"{p}_q", f"{m}.attn.q", query_heads, B_R5),
        Hook(f"{p}_k_proj", f"{m}.attn.k_proj", token_heads, B_R5),
        Hook(f"{p}_k", f"{m}.attn.k", token_heads, B_R5),
        Hook(f"{p}_v", f"{m}.attn.v", token_heads, B_R5),
        Hook(f"{p}_probs", f"{m}.attn.probs", ("rows", "batch", "heads", queries, "tokens"), B_R5),
        Hook(f"{p}_attn_out", f"{m}.attn.out", ("rows", "batch", queries, "dim"), B_R4),
        Hook(f"{p}_attn_residual", f"{m}.attn_residual", ("rows", "batch", queries, "dim"), B_R4),
        Hook(f"{p}_mlp_out", f"{m}.mlp_out", ("rows", "batch", queries, "dim"), B_R4),
        Hook(f"{p}_output", f"{m}.output", ("rows", "batch", queries, "dim"), B_R4),
    ]


def icl_hooks(l: int) -> list[Hook]:
    """ICL layer l: everything but the MLP hidden layer and the key projection (k = its projection)."""
    m, heads = f"icl_predictor.tf_icl.blocks.{l}", ("batch", "heads", "rows", "dim")
    return [
        Hook(f"layer_{l}_input", f"{m}.input", ROWS, B_R),
        Hook(f"layer_{l}_query_in", f"{m}.query_in", ROWS, B_R),
        Hook(f"layer_{l}_key_value_in", f"{m}.key_value_in", ROWS, B_R),
        Hook(f"layer_{l}_attn_q_proj", f"{m}.attn.q_proj", heads),
        Hook(f"layer_{l}_attn_q_base", f"{m}.attn.q_base", ("batch", "heads", "dim"), reshape="head_channels"),
        Hook(f"layer_{l}_attn_q_mod", f"{m}.attn.q_mod", heads),
        Hook(f"layer_{l}_attn_q", f"{m}.attn.q", heads),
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


COMMON_HOOKS: list[Hook] = [
    Hook("preprocess_imputed", "preprocessor.imputed", ROW_F, B_R),
    Hook("preprocess_used_features", "preprocessor.used_features", ("batch", "features")),
    Hook("preprocess_standardized", "preprocessor.standardized", ROW_F, B_R),
    Hook("preprocess_outliers_clipped", "preprocessor.outliers_clipped", ROW_F, B_R),
    Hook("preprocess_output", "preprocessor.output", ROW_F, B_R),
    Hook("embedding_cell_tokens", "col_embedder.projected", CELLS, B_R4),
    Hook("embedding_cells", "col_embedder.cells", CELLS, B_R4),
    *(h for b in range(COL_BLOCKS) for h in column_hooks(b)),
    *(h for b in range(ROW_BLOCKS) for h in row_hooks(b)),
    Hook("row_embedding", "row_interactor.output", ROWS, B_R),
    Hook("icl_input", "icl_predictor.input", ROWS, B_R),
    *(h for l in range(ICL_LAYERS) for h in icl_hooks(l)),
]
PROBES = [f"layer_{l}_probe" for l in range(ICL_LAYERS)]
# Computed next to the hooks: the valid column count, each cell's original features, the column attention
EXTRA_OUTPUTS = {
    "preprocess_num_columns": ("batch",),
    "embedding_cell_features": ("batch", "features", "group"),
    # the column attention's rollout through the inducing points (structure kind induced_attention)
    **{f"columns_{b}_attention": ("batch", "features", "rows", "rows") for b in range(COL_BLOCKS)},
}
CLASS_AXES = {"logits": ("rows", "batch", "classes"), "probs": ("rows", "batch", "classes"),
              "pred": ("rows", "batch"), "accuracy": ("batch",)}
REGRESSION_AXES = {"quantiles": ("rows", "batch", "quantiles"), "mean": ("rows", "batch"),
                   "median": ("rows", "batch"), "lower": ("rows", "batch"), "upper": ("rows", "batch"),
                   "r2": ("batch",), "rmse": ("batch",)}
DYNAMIC = {"rows", "batch", "features", "tokens"}


def induced_attention(to_points: torch.Tensor, from_points: torch.Tensor) -> torch.Tensor:
    """How much each row reads from each train row through a cell's inducing points: the head-averaged
    rows <- points map times the head-averaged points <- rows map (attention rollout). to_points
    (B, C, H, M, R), from_points (B, C, H, R, M) -> (B, C, R, R); rows sum to 1, columns of test rows are 0."""
    return from_points.mean(dim=2) @ to_points.mean(dim=2)


class Variant:
    """One registry entry (duck-typed like an exporter module: build(), sample_inputs())."""

    def __init__(self, variant: str):
        self.variant = variant
        self.task = "classification" if variant == "classifier" else "regression"
        self.checkpoint = CHECKPOINTS[variant]
        regression = self.task == "regression"
        self.hooks = [*COMMON_HOOKS[:5], *([Hook("preprocess_target", "target_scaler.output", ("rows", "batch"),
                                                 (1, 0))] if regression else []), *COMMON_HOOKS[5:]]
        readout = (REGRESSION_AXES, REGRESSION_SUFFIXES) if regression else (CLASS_AXES, ("logits", *READOUT_SUFFIXES))
        axes, suffixes = readout
        self.output_axes = {
            **{h.name: h.axes for h in self.hooks}, **EXTRA_OUTPUTS,
            **{f"{p}_{s}": axes[s] for p in PROBES for s in suffixes},
            **{f"final_{s}": axes[s] for s in suffixes},
        }
        self.output_names = list(self.output_axes)

    def sample_inputs(self, rows: int = 60, train_size: int = 50, batch: int = 1, seed: int = 0,
                      dataset: str | None = None) -> dict[str, torch.Tensor]:
        """Raw real-data inputs for the exported graph (a classification dataset's labels serve as
        regression targets when one is named for the regressor, e.g. by scripts/output_size.py)."""
        dataset = dataset or ("iris" if self.task == "classification" else "diabetes")
        x_raw, y = sample_task(dataset, rows, batch, seed)
        inputs = {"x": torch.from_numpy(x_raw), "y": torch.from_numpy(y),
                  "train_size": torch.tensor(train_size, dtype=torch.int64)}
        if self.task == "classification":
            inputs["num_classes"] = torch.tensor(int(y.max()) + 1, dtype=torch.int64)
        return inputs

    def graph(self, model: nn.Module | None = None) -> "TabICLGraph":
        return TabICLGraph(model or load_model(self.checkpoint, self.variant), self).eval()

    def build(self) -> ExportSpec:
        axes = {"x": ("rows", "batch", "features"), "y": ("rows", "batch"), **self.output_axes}
        return ExportSpec(
            name=f"tabicl_v2_{self.variant}",
            module=self.graph(),
            sample_inputs=self.sample_inputs(),
            output_names=self.output_names,
            dynamic_axes=dynamic_axes_from(axes, DYNAMIC),
            check_tolerance=ONNX_TOLERANCE,
            metadata={
                "title": "TabICLv2",
                "task": self.task,
                "config": {**V2_CONFIG, "max_classes": MAX_CLASSES if self.task == "classification" else 0},
                **({"softmax_temperature": SOFTMAX_TEMPERATURE} if self.task == "classification" else {}),
                "output_axes": self.output_axes,
                "structure": structure(self.task),
                "notes": notes(self.task),
            },
        )


class TabICLGraph(nn.Module):
    """The exported graph: raw x (rows, batch, F), y (rows, batch), train_size[, num_classes] ->
    preprocessing -> model -> logit lens and readouts, in the variant's output order."""

    def __init__(self, model: nn.Module, variant: Variant):
        super().__init__()
        self.model = model
        self.variant = variant
        self.regression = variant.task == "regression"
        self.preprocessor = Preprocessor()
        self.target_scaler = TargetScaler()
        self.hooks = HookCapture()
        modules = dict(model.named_modules()) | {f"preprocessor.{n}": m for n, m in self.preprocessor.named_modules()}
        modules |= {f"target_scaler.{n}": m for n, m in self.target_scaler.named_modules()}
        for hook in variant.hooks:
            self.hooks.register(modules[hook.module], hook.module)

    def forward(self, x, y, train_size, num_classes=None):
        x_b, y_b = x.permute(1, 0, 2), y.T
        x_model, num_columns = self.preprocessor(x_b, train_size)
        if self.regression:
            y_model, y_mean, y_scale = self.target_scaler(y_b, train_size)
        else:
            y_model = y_b
        out = self.model(x_model, y_model, train_size, num_columns)
        captured = self.hooks.take()
        outputs = {h.name: take(captured[h.module], h) for h in self.variant.hooks}

        group = self.model.col_embedder.index(num_columns, x_model)  # (B, C, G)
        source = kept_index(outputs["preprocess_used_features"])  # (B, F) original index of kept column j
        features = source.gather(1, group.flatten(1)).unflatten(1, group.shape[1:])
        cell = (group[:, :, :1] * 0 + 1).cumsum(dim=1) - 1  # (B, C, 1) 0..C-1 from the data
        outputs["preprocess_num_columns"] = num_columns
        outputs["embedding_cell_features"] = torch.where(cell < num_columns[:, None, None], features, -1)
        for b in range(COL_BLOCKS):
            outputs[f"columns_{b}_attention"] = induced_attention(outputs[f"columns_{b}_inducing_probs"],
                                                                  outputs[f"columns_{b}_probs"])

        decode = self.model.icl_predictor.decode
        raw = {probe: decode(captured[f"icl_predictor.tf_icl.blocks.{l}.output"]).permute(B_R)
               for l, probe in enumerate(PROBES)}
        raw["final"] = out.permute(B_R)
        if self.regression:
            for prefix, quantiles in raw.items():
                outputs.update(regression_readout(prefix, quantiles, y, train_size, y_mean[:, 0], y_scale[:, 0],
                                                  NUM_QUANTILES))
        else:
            outputs.update({f"{prefix}_logits": logits for prefix, logits in raw.items()})
            readouts(outputs, [*PROBES, "final"], y, train_size, num_classes, SOFTMAX_TEMPERATURE)
        return tuple(outputs[name] for name in self.variant.output_names)


def structure(task: str) -> dict:
    """The structure spec (see tfm_viz/structure.py): the stages of the forward pass, in order."""
    regression = task == "regression"
    cols, rows = "columns_{layer}", "rows_{layer}"
    ind, out = "Inducing points ← rows", "Rows ← inducing points"
    qassmax = r"\tilde{q} = q \odot s(\log n_{\text{train}}) \odot \big(1 + \tanh(g(q))\big)"
    ln = r"\operatorname{LN}"
    preprocessing = [
        stage("imputed", "Impute", "preprocess_imputed", "row_vectors",
              r"x_{ij} \leftarrow \bar{x}_{j,\text{train}} \text{ where missing}", inputs={"from": SECTION_INPUT}),
        stage("used_features", "Drop constant features", "preprocess_used_features", "feature_mask",
              r"\text{keep } x_j \text{ if the train rows have two distinct values}", inputs={"from": "imputed"}),
        stage("standardized", "Standardize", "preprocess_standardized", "row_vectors",
              r"\operatorname{clip}\left(\frac{x - \mu_{\text{train}}}{\sigma_{\text{train}} + 10^{-6}},\ \pm 100\right)",
              inputs={"from": "imputed"}),
        stage("outliers_clipped", "Soft-clip outliers", "preprocess_outliers_clipped", "row_vectors",
              r"\operatorname{clip}\big(x,\ \mu \pm (4\sigma + \log(1 + |x|))\big),\ \mu, \sigma \text{ of the train inliers}",
              inputs={"from": "standardized"}),
        stage("model_input", "Model input", "preprocess_output", "row_vectors", r"[\,x_{\text{kept}},\ 0\,]",
              inputs={"from": "outliers_clipped"}),
    ]
    if regression:
        preprocessing.append(stage("target", "Standardize target", "preprocess_target", "target_values",
                                   r"\tilde{y} = \frac{y - \mu_{y,\text{train}}}{\sigma_{y,\text{train}}}"))
    label = r"+\ \tilde{y}\, w_y + b_y \quad (\text{train rows})" if regression else \
        r"+\ \operatorname{onehot}(y)\, W_y + b_y \quad (\text{train rows})"
    if regression:
        final = {"pred": "final_mean", "median": "final_median", "lower": "final_lower", "upper": "final_upper",
                 "quantiles": "final_quantiles", "r2": "final_r2", "rmse": "final_rmse"}
        lens = {key: f"layer_{{layer}}_probe_{suffix}" for key, suffix in
                (("pred", "mean"), ("lower", "lower"), ("upper", "upper"), ("quantiles", "quantiles"),
                 ("r2", "r2"), ("rmse", "rmse"))}
        prediction = stage("final", "Prediction", "final_quantiles", "quantiles",
                           r"\operatorname{sort}\big(\operatorname{decoder}(\operatorname{LN}(x))\big) \cdot \sigma_y + \mu_y,\ "
                           r"\hat{y} = \operatorname{mean}",
                           inputs={"from": SECTION_INPUT})
        output_text = (f"The final LayerNorm and decoder turn each row's vector into {NUM_QUANTILES} quantiles of the "
                       "target; their mean is the prediction, the 10% and 90% quantiles bound the interval.")
    else:
        final = {"probs": "final_probs", "pred": "final_pred", "accuracy": "final_accuracy"}
        lens = {"probs": "layer_{layer}_probe_probs", "accuracy": "layer_{layer}_probe_accuracy"}
        prediction = stage("final", "Prediction", "final_probs", "class_probs",
                           r"\operatorname{softmax}\big(\operatorname{decoder}(\operatorname{LN}(x)) / 0.9\big)",
                           inputs={"from": SECTION_INPUT})
        output_text = "The final LayerNorm and decoder turn each test row's vector into class probabilities."
    return {
        "task": task,
        "inputs": {"x": "features", "y": "targets" if regression else "labels", "train_size": "train_size",
                   **({} if regression else {"num_classes": "num_classes"})},
        "limits": {"max_features": MAX_FEATURES, **({} if regression else {"max_classes": MAX_CLASSES})},
        "final": final,
        "logit_lens": {"section": "layer", "source": "final_head", **lens},
        "cells": {"section": "rows", "features": "embedding_cell_features", "count": "preprocess_num_columns"},
        "modules": {
            "input": {"description": "Imputes and standardizes the raw features with train statistics and embeds "
                                     "every group of 3 features as one 128-d cell, plus the "
                                     + ("target" if regression else "label") + " on train rows."},
            "compression": {"description": "3 set-transformer blocks attend down each column through 128 inducing "
                                           "points (columns), then 3 blocks attend across a row's cells (rows); the "
                                           "4 CLS tokens become one 512-d row vector."},
            "icl": {"description": "12 pre-norm transformer layers over the row vectors: every row attends to the "
                                   "train rows only, so test rows learn from the labelled examples in context."},
            "output": {"description": output_text},
        },
        "sections": [
            {"id": "preprocess", "title": "Preprocessing", "role": "preprocessing", "module": "input",
             "per_layer": False, "stages": preprocessing},
            {"id": "cells", "title": "Cell embedding", "role": "embedding", "module": "input", "per_layer": False,
             "stages": [
                 stage("cell_tokens", "Cell tokens", "embedding_cell_tokens", "cell_vectors",
                       r"W\, [x_{c+1}, x_{c+2}, x_{c+4}] + b \quad (\text{features mod } C)",
                       inputs={"from": SECTION_INPUT}),
                 stage("cells", "+ Label", "embedding_cells", "cell_vectors", label, inputs={"from": "cell_tokens"}),
             ]},
            {"id": "columns", "title": "Compression layer · columns", "role": "layer", "module": "compression",
             "per_layer": True, "layers": {"count": COL_BLOCKS, "heads": COL_HEADS}, "stages": [
                 stage("cells_in", "Cells", f"{cols}_input", "cell_vectors", r"x_{\text{cells}}",
                       inputs={"from": SECTION_INPUT}, part="Column attention"),
                 stage("inducing", ind, f"{cols}_inducing_probs", "point_row_attention",
                       r"\operatorname{softmax}_{\text{train rows}}\left(\frac{\tilde{q}_I k^\top}{\sqrt{d}}\right)",
                       inputs={"from": "cells_in"}, part="Column attention", breakdown=[
                           stage("q_proj", "Query (inducing points)", f"{cols}_inducing_q_proj", "point_head_vectors",
                                 rf"q = {ln}(I)\, W_Q"),
                           stage("q_base", "Length scale", f"{cols}_inducing_q_base", "head_channels",
                                 r"s(\log n_{\text{train}}),\ \text{one scale per channel}"),
                           stage("q_mod", "Query modulation", f"{cols}_inducing_q_mod", "point_head_vectors",
                                 r"1 + \tanh(g(q))"),
                           stage("q", "Scaled query", f"{cols}_inducing_q", "point_head_vectors", qassmax),
                           stage("k", "Key (rows)", f"{cols}_inducing_k", "cell_head_vectors", rf"k = {ln}(x)\, W_K"),
                           stage("v", "Value (rows)", f"{cols}_inducing_v", "cell_head_vectors", rf"v = {ln}(x)\, W_V"),
                           stage("induced", "Updated inducing points", f"{cols}_induced", "point_vectors",
                                 r"H = I + \operatorname{attn},\ \text{then } H + \operatorname{MLP}(H)"),
                       ]),
                 stage("col_probs", out, f"{cols}_probs", "row_point_attention",
                       r"\operatorname{softmax}_{\text{points}}\left(\frac{q k_H^\top}{\sqrt{d}}\right)",
                       inputs={"from": "inducing"}, part="Column attention", breakdown=[
                           stage("q", "Query (rows)", f"{cols}_q", "cell_head_vectors", rf"q = {ln}(x)\, W_Q"),
                           stage("k", "Key (inducing points)", f"{cols}_k", "point_head_vectors", rf"k = {ln}(H)\, W_K"),
                           stage("v", "Value (inducing points)", f"{cols}_v", "point_head_vectors", rf"v = {ln}(H)\, W_V"),
                       ]),
                 stage("col_attention", "Column attention", f"{cols}_attention", "induced_attention",
                       r"\bar{P}_{\text{rows} \leftarrow \text{points}}\ \bar{P}_{\text{points} \leftarrow \text{rows}},\ \ \bar{P} = \operatorname{mean}_h P_h",
                       inputs={"to_points": "inducing", "from_points": "col_probs"}, part="Column attention"),
                 stage("col_attn_out", "Attention output", f"{cols}_attn_out", "cell_vectors",
                       r"\operatorname{concat}(\text{heads})\, W_O", inputs={"from": "col_probs"}, part="Column attention"),
                 stage("col_residual", "Add", f"{cols}_attn_residual", "residual_add", r"h = x + \operatorname{attn}(x)",
                       inputs={"x": "cells_in", "sublayer": "col_attn_out"}, part="Column attention"),
                 stage("col_mlp", "MLP", f"{cols}_mlp_out", "cell_vectors",
                       rf"\operatorname{{GELU}}({ln}(h)\, W_1)\, W_2", inputs={"from": "col_residual"}, part="Column attention"),
                 stage("col_output", "Add", f"{cols}_output", "residual_add", r"h + \operatorname{MLP}(h)",
                       inputs={"x": "col_residual", "sublayer": "col_mlp"}, part="Column attention"),
             ]},
            {"id": "rows", "title": "Compression layer · rows", "role": "layer", "module": "compression",
             "per_layer": True, "layers": {"count": ROW_BLOCKS, "heads": ROW_HEADS}, "tokens": {"readout": NUM_CLS},
             "stages": [
                 stage("tokens", "Tokens", f"{rows}_input", "token_vectors",
                       r"[\,\text{CLS}_1, \dots, \text{CLS}_4,\ \text{cells}\,] \text{ (layer 1), else the previous layer's tokens}",
                       inputs={"from": SECTION_INPUT}, part="Row attention"),
                 stage("row_probs", "Token attention", f"{rows}_probs", "token_attention",
                       r"\operatorname{softmax}_{\text{tokens of the row}}\left(\frac{q k^\top}{\sqrt{d}}\right)",
                       inputs={"from": "tokens"}, part="Row attention", breakdown=[
                           stage("q_proj", "Query projection", f"{rows}_q_proj", "token_head_vectors", rf"{ln}(x)\, W_Q"),
                           stage("q", "Query + RoPE", f"{rows}_q", "token_head_vectors",
                                 r"q = \operatorname{RoPE}(\cdot),\ \text{position} = \text{token index}"),
                           stage("k_proj", "Key projection", f"{rows}_k_proj", "token_head_vectors", rf"{ln}(x)\, W_K"),
                           stage("k", "Key + RoPE", f"{rows}_k", "token_head_vectors", r"k = \operatorname{RoPE}(\cdot)"),
                           stage("v", "Value", f"{rows}_v", "token_head_vectors", rf"v = {ln}(x)\, W_V"),
                       ]),
                 stage("row_attn_out", "Attention output", f"{rows}_attn_out", "token_vectors",
                       r"\operatorname{concat}(\text{heads})\, W_O", inputs={"from": "row_probs"}, part="Row attention"),
                 stage("row_residual", "Add", f"{rows}_attn_residual", "residual_add", r"h = x + \operatorname{attn}(x)",
                       inputs={"x": "tokens", "sublayer": "row_attn_out"}, part="Row attention"),
                 stage("row_mlp", "MLP", f"{rows}_mlp_out", "token_vectors",
                       rf"\operatorname{{GELU}}({ln}(h)\, W_1)\, W_2", inputs={"from": "row_residual"}, part="Row attention"),
                 stage("row_output", "Add", f"{rows}_output", "residual_add", r"h + \operatorname{MLP}(h)",
                       inputs={"x": "row_residual", "sublayer": "row_mlp"}, part="Row attention"),
             ]},
            {"id": "row_vector", "title": "Row embedding", "role": "embedding", "module": "compression",
             "per_layer": False, "stages": [
                 stage("row_vector", "Row vector", "row_embedding", "row_vectors",
                       rf"\operatorname{{concat}}_{{t=1}}^{{4}} {ln}(\text{{CLS}}_t)", inputs={"from": SECTION_INPUT}),
                 stage("icl_input", "+ Label", "icl_input", "row_vectors", label.replace("W_y", "W'_y").replace("w_y", "w'_y"),
                       inputs={"from": "row_vector"}),
             ]},
            {"id": "layer", "title": "ICL layer", "role": "layer", "module": "icl", "per_layer": True,
             "layers": {"count": ICL_LAYERS, "heads": ICL_HEADS}, "stages": [
                 *attention_stages(
                     "layer_{layer}_attn", q=r"\tilde{Q} = Q \odot s(\log n_{\text{train}}) \odot (1 + \tanh(g(Q)))",
                     k=rf"K = {ln}(x)\, W_K", v=rf"V = {ln}(x)\, W_V", scores=r"S = \frac{\tilde{Q} K^\top}{\sqrt{d}}",
                     breakdowns={
                         "q": [stage("query_in", "Norm", "layer_{layer}_query_in", "row_vectors", rf"{ln}(x)"),
                               stage("q_proj", "Projection", "layer_{layer}_attn_q_proj", "head_vectors", r"Q = \cdot\, W_Q"),
                               stage("q_base", "Length scale", "layer_{layer}_attn_q_base", "head_channels",
                                     r"s(\log n_{\text{train}}),\ \text{one scale per channel}"),
                               stage("q_mod", "Query modulation", "layer_{layer}_attn_q_mod", "head_vectors",
                                     r"1 + \tanh(g(Q))"),
                               stage("q", "Query", "layer_{layer}_attn_q", "query", r"\tilde{Q}")],
                         "k": [stage("key_value_in", "Norm", "layer_{layer}_key_value_in", "row_vectors", rf"{ln}(x)"),
                               stage("k", "Key", "layer_{layer}_attn_k", "key", r"K = \cdot\, W_K")],
                         "v": [stage("key_value_in", "Norm", "layer_{layer}_key_value_in", "row_vectors", rf"{ln}(x)"),
                               stage("v", "Value", "layer_{layer}_attn_v", "value", r"V = \cdot\, W_V")],
                     }),
                 stage("attn_residual", "Add", "layer_{layer}_attn_residual", "residual_add", r"h = x + \operatorname{attn}(x)",
                       inputs={"x": SECTION_INPUT, "sublayer": "attn_out"}, part="Attention"),
                 stage("mlp_out", "MLP", "layer_{layer}_mlp_out", "row_vectors", rf"\operatorname{{GELU}}({ln}(h)\, W_1)\, W_2",
                       inputs={"from": "attn_residual"}, part="MLP", breakdown=[
                           stage("mlp_norm", "Norm", "layer_{layer}_mlp_norm", "row_vectors", rf"{ln}(h)"),
                           stage("mlp_out", "MLP output", "layer_{layer}_mlp_out", "row_vectors", r"\operatorname{GELU}(\cdot\, W_1)\, W_2"),
                       ]),
                 stage("output", "Add", "layer_{layer}_output", "residual_add", r"h + \operatorname{MLP}(h)",
                       inputs={"x": "attn_residual", "sublayer": "mlp_out"}, part="MLP"),
             ]},
            {"id": "final", "title": "Prediction", "role": "prediction", "module": "output", "per_layer": False,
             "stages": [prediction]},
        ],
    }


def notes(task: str) -> dict:
    regression = task == "regression"
    lo, hi = (round(100 * a) for a in INTERVAL)
    common = {
        "x": f"(rows, batch, features) raw features, train rows first, at most {MAX_FEATURES} features; NaN = missing",
        "train_size": "int64 scalar; every row attends only to rows < train_size (ICL, column inducing points)",
        "preprocess_*": "one ensemble member of upstream's preprocessing (normalization 'none', no feature or class "
                        "shuffle), fitted on the train rows; preprocess_output has the kept features first, 0 after",
        "preprocess_num_columns": "(batch,) int64 number of kept features = valid cells",
        "embedding_cell_features": "(batch, cells, 3) int64 original feature index of each cell's group members "
                                   "(features c+1, c+2, c+4 of the kept ones, circular); -1 for cells past "
                                   "preprocess_num_columns",
        "columns_{b}_*": "column embedding per cell: 128 inducing points attend to the train rows (inducing_*, with "
                         "QASSMax: q_proj, q_base (per-head channel scale from log n), q_mod, q), then every row "
                         "attends to the updated points",
        "columns_{b}_attention": "(batch, cells, rows, rows) attention rollout through the inducing points: mean over "
                                 "heads of columns_{b}_probs times mean over heads of columns_{b}_inducing_probs",
        "rows_{b}_*": "row interaction over [4 CLS tokens, cells] of each row with RoPE; the last block updates only "
                      "the CLS tokens",
        "layer_{l}_attn_q*": "QASSMax: q = q_proj * q_base * q_mod, q_base (batch, heads, dim) from log(train rows)",
        "layer_{l}_attn_probs": "(batch, heads, rows, rows) softmax over keys < train_size; columns >= train_size are 0",
        "layer_{l}_probe_*": "raw logit lens: the final LayerNorm + decoder applied to layer l's output (untrained; "
                             "layer 11's equals final)",
    }
    if regression:
        return {**common,
                "y": "(rows, batch) target as float; train rows feed the model (standardized with their mean and "
                     "population std), test rows only feed the r2 / rmse outputs (NaN = unknown)",
                "preprocess_target": "(rows, batch) the standardized target the model reads on train rows",
                "*_quantiles": f"(rows, batch, {NUM_QUANTILES}) the predicted quantiles at levels i / 1000, sorted, "
                               "in target units",
                "*_mean": "(rows, batch) the prediction: mean of the quantiles; *_median the 50% quantile",
                "*_lower / *_upper": f"(rows, batch) the {lo}% and {hi}% quantiles",
                "*_r2 / *_rmse": "(batch,) R² and RMSE of *_mean over the test rows with a known target"}
    return {**common,
            "y": "(rows, batch) class index as float; train rows feed the model, test rows only feed the accuracy "
                 "outputs (-1 = unknown label)",
            "num_classes": "int64 scalar; probabilities cover the first num_classes classes",
            "*_probs": f"softmax(logits[..., :num_classes] / {SOFTMAX_TEMPERATURE}), 0 for classes >= num_classes"}


CLASSIFIER = Variant("classifier")
REGRESSOR = Variant("regressor")
