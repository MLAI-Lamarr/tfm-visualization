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
uv run python scripts/publish_web.py                       # exports + dataset presets -> web/static/data/
cd web && npm install && npm run dev                       # frontend on localhost (needs publish_web.py first)
uv run python scripts/make_dataset_golden.py              # regenerate tests/fixtures/datasets_golden.json (TS sampler parity)
cd web && npm run check && npm run test:unit && npm run test:e2e   # typecheck; vitest; Playwright against the published model
./start.sh [--publish] [--port N]                          # set up what is missing, run the dev server in the background (.run/)
./stop.sh
```

Node 22 via nvm. The frontend is localhost-only for now (hosting is undecided).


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
  - `data.py`: `sample_task()`, which draws raw row subsets of iris / breast_cancer / wine (numpy; for fixtures, exports and tests only)
  - `datasets/`: the web app's datasets, defined by spec files (see below): `spec.py` (JSON format, validation), `csvfile.py` (CSV rules), `expr.py` (expression language), `prng.py` (mulberry32), `sampler.py` (draw order), `__init__.py` (`catalog()`, `preset()`)
  - `exporters/__init__.py`: `REGISTRY` of model name → exporter module
  - `exporters/base.py`: `ExportSpec`, `HookCapture`
  - `exporters/readout.py`: shared classification readout (probs, pred, accuracy) inside the graph
  - `exporters/<model>.py`: `build() -> ExportSpec`, the hook wrapper, `sample_inputs()`
- `scripts/export_onnx.py`: generic CLI. Writes `exports/<model>/{<model>.onnx, manifest.json, sample.npz}`. `exports/` is gitignored.
- `scripts/download_weights.py`: `CHECKPOINTS` table of url → path per model.
- `scripts/make_reference.py`: reference fixture from the upstream code.
- `scripts/publish_web.py`: splits each export's ONNX file into 16 MB chunks and writes `web/static/data/{index.json, models/<model>/, datasets/<name>.json}` (gitignored). The manifest gets `chunks`, `onnx_bytes` and `onnx_sha256` (the browser cache key).
- `tfm_viz/structure.py`: the **structure spec** schema (`KINDS`, `SECTION_ROLES`, `INPUT_BINDINGS`, `stage()`, `add_norm_breakdown()`, `validate_structure()`). It describes **what the graph computes, not how it is shown**: sections are the forward pass's blocks in order, each with a `role` (preprocessing / embedding / layer / prediction); every stage names its output's `kind` and its named `inputs` (`{slot: earlier stage id or "input"}`, the dataflow). `KINDS` gives each kind fixed axes (the rank is checked) and fixed input slots: shape kinds (`row_vectors`, `feature_mask`, `head_vectors`, `class_probs`) take one optional `from`; operation kinds must fill every slot: `query` / `key` / `value` {from}, `attention_scores` {query, key}, `attention_probs` {scores}, `attention_context` {probs, value}, `add_norm` {x, sublayer} (x is the residual). A stage may also carry a `part` (sub-block, e.g. Attention / MLP) and a `breakdown` (the steps that compute it; leaves without inputs). Each exporter writes `metadata["structure"]`; `export_onnx.py` validates it before writing the manifest. Presentation (renderers, collapsing, the logit lens column) is decided in `web/`.
- `datasets/*.json` (committed; invalid = publish and pytest fail) and `datasets/local/*.json` (gitignored; invalid = skipped with a warning): **dataset specs**, one per file, the file name is the dataset name. `source` is `sklearn` (`name`: iris), `synthetic` (`features`: `[{name, value}]` expressions that may use earlier features, `label`: an expression whose value is the class index, `classes`) or `csv` (`file` next to the spec, optional `target` (default: last column) and `exclude`; rows / train_size default to min(60, rows) and rows − max(10, classes)). A `.csv` that no spec in its folder names is a csv dataset with the defaults. Optional: `rows` / `train_size` / `samples` / `seed` (60 / 50 / 20 / 0), `label_noise`, `balanced`, `missing`. Built in: iris, penguins (Palmer penguins CSV, CC0, text columns excluded), linear, xor, circle, int_sum. `preset()` writes each spec's pre-drawn samples (sample i uses seed + i; "Resample" steps through them) with `title`, `description`, `group` (real / synthetic), `formula` and the raw `spec`; missing cells are null in the JSON.
  - CSV rules (`csvfile.py`, ported to `web/src/lib/datasets/csv.ts`): own RFC 4180 parser (quotes, CRLF / LF, BOM), separator , ; or tab detected from the header, dot decimals only, missing = empty / NA / N/A / NaN / null / ? / -. Text in a feature column is an error (`CsvError` with a `code`) unless the column is excluded; text is never encoded. Target: rows where it is missing are dropped, classes sorted (numbers by value, text by code point), 2 to 10. `tests/fixtures/csv_cases.json`: the hand-written cases both readers must pass (the CSV text inline, a BOM and CR as escapes).
  - Everything is designed to be ported to TypeScript (the formula creator is planned): the PRNG is mulberry32 (bit-identical to JavaScript, golden values in `tests/test_datasets.py`), the expression language has its own math-style parser (`^`, `and` / `or` / `xor` / `not`, `bin(v, edges...)`, `normal` / `uniform` / `integer`; JavaScript float semantics, no short-circuit) and `sampler.py`'s docstring fixes the order of random draws.
  - Every class appears in train and test (the split takes one row per class for each side first). Balanced = per-class quota by rejection sampling.
- `web/`: the frontend (see below).
- `notebooks/`: usage notebooks (ipykernel and matplotlib are dev dependencies).
- `tests/`: parity tests per model, plus `test_structure.py` (every model's structure spec names real graph inputs/outputs with the rank of its kind; `Kind`, `Slot`, `SectionRole` and `InputBinding` in `web/src/lib/types.ts` match the Python vocabulary), `test_datasets.py` (PRNG, expressions, sampling rules, every committed spec), `test_csv.py` (the shared CSV cases, csv specs, Python still draws `fixtures/datasets_golden.json`, written by `scripts/make_dataset_golden.py`). `tests/fixtures/` holds the reference `.npz` files.

## Web frontend (`web/`)

SvelteKit 3 + Svelte 5 (runes), static adapter, TypeScript, onnxruntime-web 1.30.0 (WASM). Plain CSS with tokens in `src/app.css`. Imports use the `#lib/...` subpath alias **with file extensions** (`#lib/types.ts`, `#lib/state/app.svelte.ts`).

**Ground rule: no computation in `web/`.** Everything shown about the model is an ONNX output. `web/` may build input data: parse and check CSV files, draw samples (`src/lib/datasets/`, ports of `tfm_viz/datasets/` that reproduce Python's samples exactly). Beyond that the frontend only packs inputs (`src/lib/feeds.ts`, driven by `structure.inputs`), indexes outputs (`src/lib/tensor.ts`) and renders. Display-only exceptions: color domains (`viz/domain.ts`) and the probes' predicted class in `ReadoutView` (the largest probability, because the structure names no probe prediction; the final prediction is the graph's `final.pred`).

- `src/lib/datasets/`: imported CSV datasets. `prng.ts`, `csv.ts`, `sampler.ts` (table sources only so far), `spec.ts` (csv spec defaults and checks, `importedDataset()`: name `imported:<id>`, group `imported`), `store.ts` (IndexedDB: file text + spec; imports stay in the browser, never in the repo). vitest (`*.test.ts`, config in `vite.config.ts`) runs the shared CSV cases and compares with the golden samples.
- `src/lib/engine/`: `worker.ts` (onnxruntime session in a Web Worker), `chunks.ts` (fetch chunks, Cache API keyed by model + sha256), `engine.ts` (main-thread client; serializes runs, newer requests supersede waiting ones), `protocol.ts`.
- `src/lib/state/app.svelte.ts`: `App` state: dataset preset (`index.json` lists them, real first; the first one opens) and its current pre-drawn sample (read-only rows and labels; "Resample" steps to the next), train size, `rowLines` (`BORDER_ROWS` = 10 rows on each side of the split, the rest collapsed into expandable gap lines) and expanded features, live/manual mode (300 ms debounce), latest result, `pinned` (`pick(row)` pins; a second click on the pinned row keeps it, nothing unpins), `inspected` (the row dialog's `RowTarget`; `inspect(row, target)` pins without toggling and opens it, `step(±1)` moves the pin).
- `src/lib/layout.ts`: the flow's fixed heights (row = 36 px, tall enough for three sub-strips; split border, section / part / arc / column-title headers), set as CSS variables (`--row-h`, ...) on the page; `blocks()` / `rowCenters()` turn `App.rowLines` into drawable runs and row positions (a collapsed gap's spacer carries `hidden`, its row count). The input table and every column stack the same lines, so rows align across the flow by construction.
- `src/lib/renderers/`: generic components (`RowMatrix`, `FeatureMask`, `HeadMatrix`, `AttentionMatrix`, `ClassProbs`); `index.ts` maps every `Kind` to one (`Record<Kind, ...>`, so a new kind fails the typecheck until it has a renderer). Each takes `{tensor, stage, ctx}` (`props.ts`: train size, class/feature names, head, `focus` = pinned row or first test row, `hover`, `lines`, `pick(row)`, `setHover`, `large`, and `inspect(row, stage)` only for flow columns: a click on a row opens the row dialog there, elsewhere it pins (`pickRow`)) and has two modes: a row-aligned flow column and the enlarged dialog. `PER_HEAD` kinds (those with a heads axis) show one head; a part with per-head stages gets the head pager. `AttentionMatrix` stands whole in the flow under a headline ("Q K Matrix" / "Attention Matrix", by kind) (320 px square, all queries × all keys, test-row keys shaded, centered on the rows over a plain background: no row bands behind the matrix columns) with the pinned query row (else the first test row) outlined; clicking a matrix row pins it, hovering only shows the cell's value (no preview). For `attention_scores`, `viz/RowArrows` draws an arrow from that row's Q sub-strip (`--series-2`) and equal arrows from every listed train row's K sub-strip (to the left) into that row, and one arrow plus a brace for a collapsed gap of train rows; for `attention_probs`, one "softmax" arrow from the scores row. When the row was pinned by a click in the attention matrix (`App.pinnedFrom`, `ctx.pinnedFrom`), the scores matrix also draws value arrows (`--series-3`) from the train rows' V sub-strips to the attention matrix's row, bundled around the top of the scores matrix; pinning anywhere else removes them. Right of the attention matrix, `viz/RowRibbons` draws wide curved ribbons (Transformer Explainer style) from the matrix's slice of the listed rows to those rows in the next column, and from each collapsed gap's slice to its summary line. Its dialog: the larger matrix plus the per-key bars of the pinned row; for `attention_probs` followed by the stages the flow leaves out (`afterAttention`: context, attention output) over every row, rows aligned with the matrix, joined by arrows at the pinned row.
- `src/lib/flow.ts`: `flowColumns(stages)`, a section's flow columns derived from the dataflow: the query and key of an `attention_scores` stage and the value of the matching `attention_context` share one `qkv` column (`components/QkvColumn.svelte`: per row three stacked sub-strips Q / K / V of the selected head, each with its own color domain; its dialog shows the three matrices side by side); an attention's context and what is computed only from it (the attention output) are not in the flow; every other stage is its own column.
- `src/lib/rowview.ts`: `rowComputation(target, data)`, what the row dialog shows for a stage (or a Q / K / V column, or a logit-lens probe): its inputs resolved through the dataflow ("input" = the previous layer's / section's output, the raw features for the first section, plus the label for the embedding), its breakdown's steps, its outputs; every term carries its `source` target for walking upstream and the flow column's color domain.
- `src/lib/components/RowDialog.svelte`: the row dialog, opened by clicking a strip in the flow (any `StageColumn`, a Q / K / V sub-strip = the whole Q / K / V computation, a logit-lens cell = that probe or the final prediction; not the attention matrices). Inputs → steps → outputs left to right; per term one vertical color column of the pinned row (first dimension on top, hover = value; all columns share one height that fits the window) with a `viz/SpectrumLegend` below; class bars, the feature mask and the label have their own forms. Clicking an input switches to the stage that computed it (changing the layer if needed); ‹ / › and ↑ / ↓ step through the rows. A decoder (a logit-lens probe or the prediction stage; `RowComputation.readout`) gets `components/ReadoutView.svelte` instead: the layer output column → the decoder (named, its weights are no graph output) → softmax (the prediction stage's formula) → class bars with % → the prediction against the true label (train rows: no prediction), then the row's class probabilities over every probe L1 … L12 and Out (one line per class, the final decoder markers only) with each decoder's test accuracy; clicking a column shows that decoder.
- `src/lib/bands.ts`: `bandAt(x, y)`, the row band (or collapsed gap) under a point. `Flow` uses it: a click on a band where no element takes the click pins the row (on a gap's line: shows or hides its rows, like its button in the table: `App.toggleGap`), hovering highlights the row; areas marked `data-no-bands` (around the attention matrices) are excluded. `FeatureMask` (not per row) uses it to find the clicked row.
- `src/lib/view.ts`: `SECTION_VIEW`, the presentation per section role (Preprocessing starts collapsed, the prediction section gets the logit lens).
- `src/lib/viz/`: rendering primitives: `Heatmap` (one canvas pixel per cell, scaled by CSS without smoothing; redrawn only when its matrix, scale or domain changes: they are read through `$derived`s, because the render context is rebuilt on every hover and props passed by spread are re-read with it, so a renderer must also keep its matrix objects stable across hovers (derive from `app.head` / a derived head number, not from `ctx`); SVG overlay for split / masked keys / pinned and hovered rows / row gaps, hover tooltip, click to pin a row), `RowStrips` (a matrix as row-aligned strips over the lines, a "⋮" for a collapsed gap; `rowSpan` stacks several sub-strips per row, as does `Heatmap`), `RowArrows`, color scales in `colors.ts` (dataviz reference palette: categorical classes in fixed slot order, sequential blue, diverging blue/gray/red; light and dark), `domain.ts` (99th-percentile color domain, display only), shared `Tooltip`, `ClassLegend`, `ColorLegend`.
- `src/lib/components/`: `SampleControls` (dataset dropdown grouped Real / Synthetic / Imported, a synthetic dataset's formula, Import CSV, Edit / Remove for an imported one, Resample), `ImportDialog` (opened by Import CSV, Edit or a file dropped on the page: 10 MB limit, preview of 8 rows with a status per column, target, column checkboxes, "Exclude text columns", title, sizes, balanced, more options; errors live) and `RunBar` above `Flow`: background bands carry each row across (hovered / pinned highlighted, a collapsed gap hatched with dashed edges; sections dim while the result is stale), then the `InputTable` column and one `FlowSection` per structure section (▾/▸ collapses it to its last stage and hides its logit lens; sections where that changes nothing have no toggle; title + layer pager, parts from `stage.part` + head pager, residual arcs from an `add_norm` stage's `x` input, measured from the column positions, labelled "residual", arrowhead down into the add & norm column; clicking an arc (or its label) opens that stage's dialog, `StageColumn`s whose title click opens `StageDialog`, which shows a stage's `breakdown` as the pinned row's computation (`BreakdownMath`: each step's formula and its values in the first dimensions, one value for per-row scalars like μ and σ) above wide row-aligned columns; `LogitLensColumn` in a section whose `SECTION_VIEW` has `logitLens`: per row every probe's and the final class probabilities, the shown layer outlined, accuracy per layer below; a click pins the row and shows that layer). The flow is ~1650 px wide with Preprocessing collapsed (the attention matrices take ~750 px); it scrolls sideways. Below the flow, `LayerNavigator` is the logit-lens summary for the pinned row (probe probabilities + accuracy per layer; click = show that layer). Train rows show gray placeholders instead of predictions in the Prediction column, the per-row logit lens and the summary (`TRAIN_ROW_NOTE`: their label is part of the input).
- `src/lib/components/InputTable.svelte`: read-only; x₀ | … | y | ŷ, "…" expands all features; the train/test border is a draggable slider, arrow keys move it by one row; the row index button pins a row.
- On screen, layers, heads, rows and dimensions are counted from 1 (`src/lib/numbering.ts`: `nr(index)`, display only). Indices stay 0-based in state, tensors, data attributes (`data-band-row`) and the ONNX output names (`layer_0_*`); e2e tests click by 0-based position but expect 1-based text.
- `vite.config.ts` copies the ort WASM runtime to `static/ort/` and sets COOP/COEP headers by middleware (SvelteKit ignores `server.headers`), so ort runs multi-threaded.
- `tests/smoke.e2e.ts`: Playwright (Chromium) smoke test, plus switching to synthetic datasets. `tests/import.e2e.ts`: importing datasets/penguins.csv (rejected until its text columns are excluded), reload, edit, remove. `tests/rows.e2e.ts`: band clicks and the row dialog (upstream inputs, row stepping, Q / K / V and add & norm, the decoder readout). `tests/attention.e2e.ts`: clicking rows in the scores and attention matrices in any order (pinning, a second click keeping the pin, value arrows, layer / head changes); arrow layers are `pointer-events: none` so they never block a matrix click.

### Adding a model

Use the `add-model` skill (`.claude/skills/add-model/SKILL.md`): trimmed model package → exporter with the full graph and structure spec → reference fixture and parity tests → `publish_web.py`. A new model should need no frontend code; only a new `kind` (a tensor no renderer can show) adds a generic renderer, and a new section role its `SECTION_VIEW` entry.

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
- 285 outputs:
  - `preprocess_normalized`, `preprocess_outliers_removed` (rows, batch, features), `preprocess_used_features` (batch, features) bool, `preprocess_output` (rows, batch, 100) = model input
  - `embedding`
  - per layer l, 23 outputs:
    - `layer_{l}_input` (rows, batch, 512): the layer's input
    - `layer_{l}_attn_q`, `_attn_k`, `_attn_v` (batch, heads, rows, head_dim=128): per-head projections
    - `layer_{l}_attn_scores` (batch, heads, rows, rows): q·kᵀ/√head_dim for all pairs, before masking
    - `layer_{l}_attn_probs` (batch, heads, rows, rows): columns ≥ train_size are 0
    - `layer_{l}_attn_context` (batch, heads, rows, head_dim): probs·v, before out_proj
    - `layer_{l}_attn_out` and `layer_{l}_mlp_out`: the raw sublayer output, before the weight
    - `layer_{l}_attn_residual` / `_mlp_residual`: x + w·sublayer, before the norm; `_attn_norm_mean`, `_attn_norm_std` (rows, batch, 1; std = √(var + ε)) and `_attn_normalized` (likewise `mlp_*`): the norm's steps. They are computed next to the original `norm1`/`norm2` op, which stays the actual forward path (a hand-written LayerNorm drifts past 1e-4 on the final logits)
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
