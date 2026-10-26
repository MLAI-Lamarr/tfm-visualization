---
name: add-model
description: Add a new tabular foundation model (e.g. TabPFN v2, TabICL) to tfm-visualization end to end - trimmed model package, full ONNX graph with view spec, parity tests, publishing to the web app. Use when the user asks to add, port or support another model.
---

# Add a model

Goal: the new model shows up in the web app with **no or almost no frontend code**. Everything model-specific lives on the Python side; `web/` only renders what the manifest's view spec describes. TabPFN v1 is the worked example for every step - read its files before writing the new ones:

| Step | TabPFN v1 example |
|---|---|
| trimmed model | `models/tabpfn_v1/` |
| exporter + view spec | `tfm_viz/exporters/tabpfn_v1.py` |
| reference fixture | `scripts/make_reference.py` |
| tests | `tests/test_tabpfn_v1.py`, `tests/test_view.py` |

Below, `<name>` is the model key (e.g. `tabpfn_v2`), the package is `tfm_<name>`.

## Ground rules

- **No computation in `web/`.** Preprocessing, post-processing (temperature, class slicing, softmax), probe decoding, predictions and accuracy are all ONNX outputs. If a view needs a number, add it as a graph output.
- **Trimmed copy, not a dependency.** Keep only the branches the released checkpoint uses; module and parameter names match upstream so `load_state_dict(strict=True)` works. Every file starts with a "Modified from ..." header; the package carries the upstream `LICENSE` and a `NOTICE` listing the changes.
- **Parity first.** Nothing is done until the trimmed model matches the upstream code within 1e-4 and ONNX matches torch.
- Ask the user before each major step when they asked for step-by-step work, and whenever a decision is theirs (see "Stop and ask").

## Stop and ask

Ask the user (don't guess) when:
- the checkpoint source or version is unclear;
- the model has **no per-layer probes** (only TabPFN v1 has them, from `../is_one_layer_enough`): the logit lens needs them, and training probes is a separate project. Options: export without probes (the navigator then needs a variant), or train them first;
- the task is not classification (regression): `tfm_viz/exporters/readout.py` and the `ClassProbs` renderer cover classification only;
- the architecture needs a visual concept none of the renderers covers (see step 5).

## 1. Trimmed model package

1. `models/<name>/tfm_<name>/`: `model.py`, `loader.py`, `preprocessing.py`, `__init__.py`; plus `pyproject.toml` (copy v1's, adjust name/description/license), `LICENSE`, `NOTICE`.
2. Hook points: a named `nn.Identity()` for every intermediate worth showing, applied inline (`x = self.attn_q(x)`). Document each one's shape in a comment.
3. Attention computed manually from the original weights so per-head Q/K/V/scores/probs/context are visible. Data-dependent sizes (train/test split) are tensors applied as masks, never Python ints or slicing.
4. Preprocessing: keep a step-by-step reference function **and** a mask-based `nn.Module` for the graph (like `preprocess()` / `Preprocessor`), with hook points on its intermediates. No data-dependent slicing: selection becomes mask + gather.
5. `loader.py`: download + `torch.load(weights_only=True, map_location="cpu")` + `strict=True`, dropping non-architecture keys through an explicit `IGNORED_KEYS` set.
6. Wire up: add `tfm_<name>` to the root `pyproject.toml` `dependencies` and `[tool.uv.sources]` (`{ workspace = true }`), run `uv sync`; add the checkpoint to `CHECKPOINTS` in `scripts/download_weights.py`.

## 2. Exporter: the full graph

`tfm_viz/exporters/<name>.py`, registered with one line in `tfm_viz/exporters/__init__.py` `REGISTRY`.

- A hooked module (model + probes → hooks + logits) using `HookCapture` from `tfm_viz/exporters/base.py`, and a graph module that runs **raw input → preprocessor → hooked model → `readout()`** for the final decoder and every probe.
- Inputs follow the classifier convention so the frontend's bindings work unchanged: `x` (rows, batch, features) raw, `y` (rows, batch), `train_size` and `num_classes` (int64 scalars), plus model-specific inputs only if a binding exists for them (`INPUT_BINDINGS` in `tfm_viz/view.py`).
- Output names: `preprocess_<hook>`, `embedding`, `layer_{l}_<hook>`, `layer_{l}_probe_{logits,probs,pred,accuracy}`, `final_{logits,probs,pred,accuracy}`. Every per-row output covers all rows.
- `dynamic_axes` for rows, batch, features (and anything else data-dependent). `build()` returns an `ExportSpec` whose `metadata` includes `default_layer_weights` if the model has such an input, `notes` per output, and `"view": view(...)`.

## 3. View spec (the only frontend "code" a model needs)

Write `view()` in the exporter with `stage()` from `tfm_viz/view.py`. Schema and renderer list: the docstring of `tfm_viz/view.py`.

- `sections` in forward-pass order; a section with `per_layer: True` uses `{layer}` in its output names and is shown for the layer picked in the navigator.
- Pick each stage's renderer by the output's shape: `RowMatrix` (rows, batch, dim), `FeatureMask` (batch, features) bool, `HeadMatrix` (batch, heads, rows, dim), `AttentionMatrix` (batch, heads, rows, rows), `ClassProbs` (rows, batch, classes). Consecutive `HeadMatrix`/`AttentionMatrix` stages become one head stack automatically.
- `formula`: a short operation, e.g. `Q = x · W_Q`. **Never show weight values or `layer_weights` controls** - only how things are multiplied.
- `layers.count` / `layers.heads`, the probe outputs for the logit lens, `final` outputs, `limits` (max features, max classes).

## 4. Reference fixture and tests

1. `scripts/make_reference_<name>.py` (or extend `make_reference.py` if it stays readable): run the **upstream** code (runtime patches only, documented in the docstring), write `tests/fixtures/<name>_reference.npz` with raw inputs, preprocessed inputs, embedding, per-layer outputs, per-head attention, probe logits, final logits.
2. `tests/test_<name>.py`, mirroring `tests/test_tabpfn_v1.py`: strict checkpoint load; preprocessing (function and module) vs fixture; layer outputs, per-head attention and probe logits vs fixture (1e-4); hook-chain consistency; the graph from raw features incl. readout; ONNX vs torch on several datasets/row counts/batch sizes (tolerance `1e-4 + 1e-5·max|tensor|`, exact for bool/int).
3. `tests/test_view.py` picks up the new model from `REGISTRY` automatically.

```bash
uv run pytest
uv run python scripts/export_onnx.py --model <name> --check   # also validates the view spec
```

## 5. Frontend

```bash
uv run python scripts/publish_web.py
cd web && npm run check && npm run test:e2e
```

Usually nothing else. Only if a stage cannot be shown by an existing renderer:
- add a **generic** renderer named for the shape it draws, not the model (e.g. `FeatureAttention` for (batch, heads, features, features)), in `web/src/lib/renderers/<Name>.svelte` using the `viz/` primitives, register it in `renderers/index.ts` (and `PER_HEAD` if it shows one head), add it to `Renderer` in `web/src/lib/types.ts` and to `RENDERERS` (with its rank) in `tfm_viz/view.py`;
- a per-model Svelte layout is the last resort - discuss with the user first.

The app currently loads the first model in `index.json`; if a second model makes a model picker necessary, raise it with the user.

## 6. Docs

Add a "<Model> specifics" section to `CLAUDE.md` (config, checkpoint quirks, hook points, probe mapping, export inputs/outputs) like the TabPFN v1 one, and extend the NOTICE's list of changes.
