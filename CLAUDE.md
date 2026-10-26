# tfm-visualization

Transformer-explainer-style visualization of tabular foundation models (TFMs). Each model is exported to one ONNX file that outputs every per-layer intermediate (per-head Q/K/V, scores, probabilities and context; sublayer outputs; residual stream; per-layer probe logits), like `../transformer-explainer/src/utils/model/export_to_onnx.py` does for GPT-2. Starting with TabPFN v1. Probes and the `task_info` residual weights come from `../is_one_layer_enough` (ICML 2026 paper, "tabular logit lens").

## Setup / commands

uv is installed at `~/.local/bin/uv`. Python 3.12, CPU-only torch (no GPU on this machine).

```bash
uv sync                                                    # creates .venv/ (PyCharm interpreter path)
uv run python scripts/download_weights.py tabpfn_v1        # base checkpoint -> weights/tabpfn_v1/
uv run python scripts/export_onnx.py --model tabpfn_v1 --check
uv run pytest                                              # parity tests: trimmed model vs reference fixture, ONNX vs torch
uv run python scripts/make_reference.py                    # regenerate tests/fixtures/tabpfn_v1_reference.npz
```

Not a git repository yet.

## Convention: trimmed forward pass + hook points

Each model is a **trimmed copy of its original inference code**, not the full upstream package:

- Only the branches the released checkpoint uses. **Module and parameter names match the original**, so `load_state_dict(strict=True)` on the original checkpoint is the first correctness check. Non-architecture keys are dropped through an explicit `IGNORED_KEYS` set.
- Intermediates are exposed through **named `nn.Identity()` hook points** inside the model. The exporter registers forward hooks on them, which store live tensors so ONNX tracing records them, and returns them next to the real output.
- Attention is computed manually from the original weights to get per-head maps. Data-dependent sizes (the train/test split) are tensors applied as masks, so they stay dynamic in ONNX.
- **License:** the package folder carries the upstream `LICENSE` and a `NOTICE` (copyright, source, list of changes, plus the MIT notice for logic ported from is_one_layer_enough). Each file starts with a "Modified from ..." header.
- **Testing:** the upstream code is not a dependency. `scripts/make_reference.py` runs the original code from `../is_one_layer_enough` (with small runtime patches) and writes a reference `.npz` fixture. Tests compare the trimmed model against it within 1e-4.

## Layout

- `pyproject.toml`: root project `tfm-viz` (package `tfm_viz`) and the **uv workspace**.
  - Members: `models/*`.
  - torch comes from the explicit `pytorch-cpu` index.
- `models/<model>/`: one trimmed model per directory, each a workspace member with its own `pyproject.toml`. The package is named `tfm_<model>` (`import tfm_tabpfn_v1`), so it never shadows the upstream package, which make_reference.py imports alongside it.
- `weights/<model>/`: base checkpoint, plus per-layer probe decoders in `decoder/decoder_layer_{k}.pth`. Gitignored.
- `tfm_viz/`:
  - `__init__.py`: path constants (`WEIGHTS_DIR`, `EXPORTS_DIR`, `FIXTURES_DIR`)
  - `data.py`: `sample_task()`, which draws raw row subsets of iris / breast_cancer / wine
  - `exporters/__init__.py`: `REGISTRY` of model name → exporter module
  - `exporters/base.py`: `ExportSpec`, `HookCapture`
  - `exporters/readout.py`: shared classification readout (probs, pred, accuracy) inside the graph
  - `exporters/<model>.py`: `build() -> ExportSpec`, the hook wrapper, `sample_inputs()`
- `scripts/export_onnx.py`: generic CLI. Writes `exports/<model>/{<model>.onnx, manifest.json, sample.npz}`. `exports/` is gitignored.
- `scripts/download_weights.py`: `CHECKPOINTS` table of url → path per model.
- `scripts/make_reference.py`: reference fixture from the upstream code.
- `notebooks/`: usage notebooks (ipykernel and matplotlib are dev dependencies).
- `tests/`: parity tests per model. `tests/fixtures/` holds the reference `.npz` files.

### Adding a model

1. Write the trimmed model in `models/<name>/tfm_<name>/` (`model.py`, `loader.py`, `preprocessing.py`), with `pyproject.toml`, `LICENSE` and `NOTICE`.
2. Add `tfm_<name>` to the root `dependencies` and to `[tool.uv.sources]` as `{ workspace = true }`.
3. Add a checkpoint entry to `scripts/download_weights.py`.
4. Write `tfm_viz/exporters/<name>.py` with `build()` and add one line to `REGISTRY`.
5. Write a reference script against the upstream code, generate the fixture, and add the parity tests.

## TabPFN v1 specifics

- Config: emsize 512, 12 layers, 4 heads, nhid 1024, 100 features, 10 classes. Post-norm, GELU, efficient eval masking, `Linear(replace_nan_by_zero)` x encoder, no final encoder norm.
- Checkpoint source: the `tabpfn_v1` **branch** of automl/TabPFN. The old `main` URL returns 404, and `main` is now TabPFN v2.
  - The `.cpkt` file holds only tensors and plain data. It loads with `torch.load(weights_only=True, map_location="cpu")`, and the CPU map is required because the tensors were saved on CUDA.
  - State-dict keys have a `module.` prefix, plus `criterion.weight`, which is ignored.
- **Probe mapping** (from `is_one_layer_enough/Experiments/fine_tuning_exp.py`): `decoder_layer_k` was trained on the output of layer k (`layer.embeddings`, no pre-norm), for k = 0..11. `decoder_layer_12` was never trained: `zip` truncates the training loop to 12 layers, and its weights are identical to the base decoder. It is not exported.
- **`layer_weights`** (12, 4) port `task_info` from is_one_layer_enough, with columns `w_attn_on_support, w_attn_on_query, w_ffn_on_support, w_ffn_on_query`:
  - The layer computes `h = norm1(x + w·attn_out)` and `out = norm2(h + w·mlp_out)`. Support columns apply to train rows, query columns to test rows.
  - A weight of 0 still runs the LayerNorm. Skipping, reordering or repeating layers (the `layers_info` sequence) is not supported.
- `scripts/make_reference.py` patches the upstream code at runtime:
  - it skips `tabpfn_v1/__init__.py`;
  - it re-adds `Optional` to `torch.nn.modules.transformer`;
  - it wraps `nn.MultiheadAttention.forward` to record per-head maps.
  It writes 3 tasks plus 3 runs with non-default weights. Its preprocessing follows `preprocess_input` ('none' transform) using the upstream `utils`.

### ONNX export (`tfm_viz/exporters/tabpfn_v1.py`)

The graph (`TabPFNGraph`) runs the whole pipeline on raw features: `Preprocessor` → `HookedTabPFN` (model + probes) → readout. **Consumers do no math** (the web frontend in particular): everything they show is a graph output.

- Inputs:
  - `x`: (rows, batch, features) f32 raw features, train rows first, ≤ 100 features, NaN = missing
  - `y`: (rows, batch) f32 class index; train rows feed the model, test rows only feed the accuracy outputs (−1 = unknown)
  - `train_size`: int64 scalar
  - `num_classes`: int64 scalar
  - `layer_weights`: (12, 4) f32, all ones for the original model
  Rows, batch, features and split are all dynamic.
- 177 outputs:
  - `preprocess_normalized`, `preprocess_outliers_removed` (rows, batch, features), `preprocess_used_features` (batch, features) bool, `preprocess_output` (rows, batch, 100) = model input
  - `embedding`
  - per layer l, 14 outputs:
    - `layer_{l}_attn_q`, `_attn_k`, `_attn_v` (batch, heads, rows, head_dim=128): per-head projections
    - `layer_{l}_attn_scores` (batch, heads, rows, rows): q·kᵀ/√head_dim for all pairs, before masking
    - `layer_{l}_attn_probs` (batch, heads, rows, rows): columns ≥ train_size are 0
    - `layer_{l}_attn_context` (batch, heads, rows, head_dim): probs·v, before out_proj
    - `layer_{l}_attn_out` and `layer_{l}_mlp_out`: the raw sublayer output, before the weight
    - `layer_{l}_post_attn`: after norm1
    - `layer_{l}_output`
    - `layer_{l}_probe_logits` (rows, batch, 10), plus the readout `_probe_probs`, `_probe_pred`, `_probe_accuracy`
  - `final_logits`, `final_probs`, `final_pred`, `final_accuracy`
  Every per-row output covers all rows; test rows are `[train_size:]`.
- Readout (`tfm_viz/exporters/readout.py`, shared by all classifiers): `probs` = softmax(logits[..., :num_classes] / 0.8), 0 for the other classes; `pred` = argmax; `accuracy` (batch,) over the test rows with y ≥ 0, NaN if none.
- `Preprocessor` (in `tfm_tabpfn_v1/preprocessing.py`) is the mask-based graph version of `preprocess()`; tests check it against `preprocess()` and the fixture. `preprocess()` stays as the step-by-step reference. Ensembling stays outside the graph.
- `HookCapture` (`tfm_viz/exporters/base.py`) registers the forward hooks; `HookedTabPFN` (preprocessed x → hooks + logits, `MODEL_OUTPUT_NAMES`) is what the paper-parity tests use.
- Opset 17, legacy TorchScript exporter (`dynamo=False`). The file is about 129 MB fp32.
- Tolerances: the paper-parity tests use 1e-4 absolute. ONNX vs torch uses `1e-4 + 1e-5·max|tensor|`, because float32 drift grows with the tensor's scale (`attn_scores` reach a few hundred, and near-zero scores come from cancelling large q·k terms). Bool and int outputs must match exactly.
- `notebooks/run_onnx_tabpfn_v1.ipynb`: runs the ONNX file on raw iris and shows predictions, per-layer probe accuracy and every attention step per layer and head.
