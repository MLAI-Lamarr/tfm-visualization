---
name: add-model
description: Add a new tabular foundation model (e.g. TabPFN v2, Mitra, Kumo Tabular medium), classifier and/or regressor, to tfm-visualization end to end - decisions to settle with the user, scaffold, trimmed model package, upstream parity fixture, full ONNX graph with structure spec and the shared classification or regression readout, frontend renderers only where a new kind needs one, paper check, docs. Use when the user asks to add, port or support another model.
---

# Add a model

Goal: the new model shows up in the web app with **little or no frontend code**. Everything model-specific lives on the Python side: the ONNX graph exports every number the page shows, and the manifest's structure spec says what the graph computes (sections with a role, stages with the `kind` of their output, the dataflow between them). `web/` decides how each kind and role is shown.

Three worked examples; read the one closer to the new model before writing anything:

| | TabPFN v1 | Kumo Tabular (small) | TabICLv2 (classifier + regressor) |
|---|---|---|---|
| shape | post-norm row transformer | cell Fourier embedding → encoder (column attention via 128 inducing points, row attention over [4 readout tokens, cells]) → pre-norm ICL transformer | cells of 3 features → 3 ISAB column blocks → 3 row blocks over [4 CLS, cells] → pre-norm ICL with QASSMax → 10 logits / 999 quantiles |
| package | `models/tabpfn_v1/` | `models/kumo_tabular/` (`layers.py` generic blocks, `model.py`) | `models/tabicl_v2/` (one package, both checkpoints) |
| exporter | `tfm_viz/exporters/tabpfn_v1.py` (hand-written output lists) | `tfm_viz/exporters/kumo_tabular.py` (`HOOKS` table: name, hook point, axes, layout) | `tfm_viz/exporters/tabicl_v2.py` (a `Variant` class, `CLASSIFIER` / `REGRESSOR`: two `REGISTRY` entries) |
| reference | `scripts/make_reference.py` (paper repo by path) | `scripts/make_reference_kumo_tabular.py` (upstream pinned in the `reference` group) | `scripts/make_reference_tabicl_v2.py` (PyPI pin, both estimators, one fixture per variant) |
| tests | `tests/test_tabpfn_v1.py` | `tests/test_kumo_tabular.py` (incl. `test_claim_*` for the paper) | `tests/test_tabicl_v2.py` (parametrized over the variants, `test_claim_*`) |
| probes | trained per layer (`logit_lens.source = "trained"`) | none: the model's own head per layer (`"final_head"`) | `"final_head"`, for both tasks |
| paper check | — | `docs/kumo_tabular_paper_check.md` | `docs/tabicl_v2_paper_check.md` |

## Ground rules

- **No computation in `web/`.** Preprocessing, post-processing (temperature, class slicing, softmax), probe decoding, predictions, accuracy, even which features a cell groups: graph outputs. Display-only exceptions: color domains (`viz/domain.ts`) and the target color scale and plot axes of regression (`viz/target.ts`).
- **Trimmed copy, not a dependency.** Only the branches the released checkpoint uses; module and parameter names match upstream so `load_state_dict(strict=True)` works; non-architecture keys go through an explicit `IGNORED_KEYS`. Every file starts with a "Modified from ..." header; the package carries the upstream `LICENSE` and a `NOTICE` (copyright, source commit, changes, third-party notices the ported files carry, where the weights come from and their license).
- **Parity first.** Nothing is done until the trimmed model matches the upstream code (1e-4) and ONNX matches torch.
- **Work in steps, ask between them.** The user wants approval before each step and a commit after it: one title line, Conventional Commits (`feat(<model>): …`), no body, no Claude trailer; on a feature branch.

## 0. Settle the decisions with the user first

Explore the upstream code (clone it into the scratchpad), then ask one question at a time (the grill-me way); each answer changes the work:

1. **Checkpoint and task**: which size / variant (the browser downloads the whole ONNX file: ~100 MB works, ~250 MB is heavy, ~850 MB is out); classifier, regressor or both. Separate checkpoints of one architecture → one package, one exporter module with a variant per checkpoint, one `REGISTRY` entry per task (`tabicl_v2_classifier`, `tabicl_v2_regressor`); each shows up under its task in the app's Task picker.
2. **Upstream reference**: a pinned commit or release in the `reference` dependency group of the root `pyproject.toml`. Check that a PyPI release really contains the code you read (`diff` the wheel against the repo): Kumo's 0.2.1 had an older recipe, so it is pinned to a git commit.
3. **Depth per block**: what each block's tensors look like (per row? per cell / feature group? per token of a row? learned points?). Show everything, outputs only, or a black box. Kumo: everything, built as generic kinds for later models.
4. **Modules**: which sections form the Input / Compression (optional: a separate block before the ICL layers turning a row's cells into one vector) / ICL / Output modules, and each module's one-sentence description for this model. Per-layer sections are titled "<module name> layer" (validated).
5. **Navigation**: one layer pager per per-layer section (`layers.count`); which selections the new axes need (cell pager, token pager, head pager) and whether a table click selects them.
6. **Norm placement**: post-norm → `add_norm` (+ `add_norm_breakdown()`, needs mean/std/normalized outputs); pre-norm → `residual_add`, the pre-norms are breakdown steps.
7. **Q/K shown**: the projection or what enters q·kᵀ (after RoPE, QK-norm, temperature, gate)? Kumo: the final q̃/k̃, every step a breakdown output.
8. **Probes / logit lens**: trained probes (only v1 has them), the model's own head applied per layer (`final_head`, label it honestly and note a TODO), or none (the frontend hides the lens without `logit_lens`).
9. **Preprocessing in the graph**: which ensemble member, which random augmentations are left out; float32 in the graph (check the drift against upstream's float64).
10. **Output budget**: per-run outputs live in the browser (v1 ~20 MB, Kumo 48–131 MB, TabICLv2 43–129 MB). Measure (`scripts/output_size.py`) and agree on which intermediates to drop. The feature cap is **global**: `structure.MAX_FEATURES` = 12 for every model (the user's rule); a model that needs a lower one is a new decision.
11. **Model picker**: already there (`?model=`, and the Task picker `?task=`); the registry order decides each task's default model.
12. **Paper check**: what the reference is (a paper, or a blog post + figure) and the deliverable (`docs/<model>_paper_check.md`).
13. **Regression** (a regressor only; see "Regression models" below): what the readout is (quantiles, a mean and an interval, or something else), the headline metric (R², with RMSE), which regression datasets the app needs, and how the row dialog and the plot show a prediction. The decisions made for TabICLv2 are the defaults.

Record the decisions in the project memory (a `<model>-plan` file) before starting.

## 1. Scaffold

```bash
uv run python scripts/new_model.py <name> --title "<Title>" --upstream <repo URL>
```

Writes `models/<name>/` (pyproject, NOTICE / LICENSE placeholders, `tfm_<name>/{__init__,model,loader,preprocessing}.py`), `tfm_viz/exporters/<name>.py` (HOOKS table, Graph, structure stub, build), `scripts/make_reference_<name>.py`, `tests/test_<name>.py` (skipped until written). It never overwrites and prints the wiring left: root `pyproject.toml` dependency + `[tool.uv.sources]` workspace entry, the `reference` group pin, `scripts/download_weights.py`, `REGISTRY` (only once the exporter builds), then `uv sync`.

## 2. Trimmed model, reference fixture, parity (one step)

- **Model**: hook points are named `nn.Identity()` applied inline, shape in a comment, **always with the batch dims** (a per-head scale of shape (H, 1, 1) broke the exporter's indexing). Attention by hand from the original weights. Data-dependent sizes as tensors / masks (`train_size`; Kumo's `num_columns` after dropped columns, mirroring upstream's own `forward_train`). Run every row as a query in every layer, even where upstream computes only test rows.
- **ONNX-safe from the start** (legacy TorchScript exporter, opset 17): `.expand(...)`, `torch.zeros_like(t)` and `torch.arange(t.shape[i])` of intermediate tensors get folded into the **sample's sizes**; the graph then fails for other feature counts. Broadcast with data-derived zeros (`zeros_shaped(t) = t.isnan() * 0` in the scaffold / `tfm_kumo_tabular.layers`), count positions with a cumsum. Write LayerNorm / RMSNorm by hand if opset 17 lacks them, but keep the original op on the forward path when a hand-written one drifts (v1's LayerNorm did; Kumo's RMSNorm didn't).
- **Preprocessing**: a step-by-step reference function and a mask-based `Preprocessor`; selection = mask + gather (Kumo: `kept_index()` moves kept columns to the front). If dropping columns changes something structural (Kumo's circular feature groups), it can't be a mask in place.
- **Loader**: download + sha256 (keep only matching downloads) + `weights_only=True, map_location="cpu"` + strict.
- **Reference script**: upstream through its public API, recipe without random augmentations, one member; wrap the attention kernel to record q / k / v / per-head probs (assert it ran once per call: chunking would split it); **forward hooks must clone** (inference paths write in place). Store per-head tensors only for layer 0 and the residual stream for every layer: Kumo's first fixture was 115 MB, the kept one 19 MB.
- **Tests** (mirror `tests/test_kumo_tabular.py`): sha256 + download rejects a wrong file; strict load; preprocessing (reference 1e-6, module ~1e-5); every hooked stage vs the fixture; hook chain identities (residual = input + out, q = q_norm · scale · gate, …); the graph from raw features incl. readout; claims of the paper (`test_claim_*`). Tolerances: 1e-4 for logits / probabilities / attention maps; a growing pre-norm residual stream needs `1e-4 + 1e-5·max|t|`.

## 3. Exporter, structure spec (one step)

- **Outputs as a table** (`HOOKS`: `Hook(name, module path, axes, permute, reshape)` from `tfm_viz/exporters/base.py`), so names, layouts (rows first for per-row tensors, `(batch, heads, rows, dim)` per head) and `dynamic_axes_from(axes, DYNAMIC)` come from one place. Output names: `preprocess_*`, `embedding_*`, `<stack>_{e}_*` for extra layer stacks (Kumo: `encoder_{e}_*`), `layer_{l}_*`, `layer_{l}_probe_{logits,probs,pred,accuracy}`, `final_*`. Readouts: `readouts(outputs, [*probes, "final"], …)` with upstream's temperature.
- **Guided tour texts**: add the model to `tfm_viz/explanations.py`: a one-line `SUMMARIES` entry and, per section id, a plain-words explanation with references to the paper (section numbers checked against the source), blog or code. `export_onnx.py` fails without them (`validate_explanations`).
- **Credits**: add the model to `tfm_viz/credits.py` (`MODEL_PACKAGES`, and `PACKAGES` for a new package: copyright, code and weights sources and licenses; a `WEIGHTS_LICENSE` file in `models/<package>/` when the weights have a license of their own). The public site ships these files with the model (`tests/test_credits.py`).
- **Measure, then curate**: `uv run python scripts/output_size.py --model <name> --rows 100 --features <cap>`. Drop MLP hidden layers, sides of the computation that aren't rows, duplicated tensors; keep what a flow column, dialog or breakdown names. Exporting every Kumo hook was 385 MB per run.
- **Structure spec** (schema: `tfm_viz/structure.py` docstring): sections in forward-pass order with `role` and `module` (plus the top-level `modules` descriptions); per-layer sections carry `layers: {count, heads}`; token sections `tokens: {readout}`; `logit_lens: {section, source, probs, accuracy}`; `cells: {section, features, count}` for models with one token per feature group. Use `attention_stages(prefix, q=…, k=…, breakdowns=…)` for an attention over rows, `add_norm_breakdown()` for post-norm, `residual_add` for pre-norm. Pick the kind by what the tensor *is*:
  - per row: `row_vectors` (rows, batch, dim), `class_probs`, `feature_mask` (batch, features);
  - per head: `query` / `key` / `value`, `attention_scores` {query, key}, `attention_probs` {scores}, `attention_context` {probs, value}, `head_vectors`, `head_scalars` (batch, heads);
  - cells / tokens / learned points: `cell_vectors`, `cell_head_vectors`, `token_vectors`, `token_head_vectors`, `token_attention`, `point_vectors`, `point_head_vectors`, `point_row_attention`, `row_point_attention`, `induced_attention` (rows × rows rollout through the points, an operation kind {to_points, from_points});
  - residuals: `add_norm` {x, sublayer} (post-norm), `residual_add` {x, sublayer} (pre-norm, the shape of x).
  Formulas are LaTeX (KaTeX, inline, no `$`; words in `\text{}`; Python raw strings), short operations like `r"\tilde{Q} = \operatorname{RMSNorm}(x W_Q) \cdot a_h \log n"`, never weight values; `web/src/lib/formulas.test.ts` typesets every published formula after `publish_web.py`.
- **Check**: `uv run python scripts/export_onnx.py --model <name> --check` (validates the structure); ONNX-vs-torch tests (`tests/onnx_parity.py`) at **row, feature and batch counts other than the sample's**, with dropped columns and NaNs. Kumo and TabICLv2 needed `3e-4 + 3e-5·max|t|` (pre-norm streams drift in late keys and scores) and probabilities within 1e-4; measure before loosening, say why in the test, and set the model's `ExportSpec.check_tolerance` so `--check` uses the same tolerance.
- **Task**: set `structure["task"]` ("classification" is the default) and fill `final` / `logit_lens` with that task's keys (`structure.FINAL_KEYS` / `LENS_KEYS`); `limits` holds `max_features: MAX_FEATURES` (+ `max_classes` for classifiers). Several per-layer sections in one module are titled "<module> layer · <part>" (TabICLv2: "Compression layer · columns", "· rows"); the frontend puts the layer number after "layer".

## 4. Frontend (one or two steps)

```bash
uv run python scripts/publish_web.py
cd web && npm run check && npm run test:unit && npm run test:e2e
```

What works without frontend code: the Task picker and the model picker (the index lists each model's `task`), one pager per per-layer section, the head / cell / token pagers (from the kinds in a part), residual arcs (any stage with an `x` input), the Q·K·V column, scores and attention matrices with arrows and ribbons, breakdown tables, the row dialog (including each Q / K / V breakdown step), the logit lens (wording by `source`), feature / class limits, and for a regressor that uses the standard regression readout everything regression: the input table's y / ŷ, the `quantiles` prediction column, the lens column and navigator with R², the row dialog's predicted distribution, the plot (ŷ heatmap / one-feature curve), and regression datasets in Import CSV and the formula creator.

Only for a **new kind** (a tensor no renderer can show):
1. Add it to `KINDS` in `tfm_viz/structure.py` and to `Kind` in `web/src/lib/types.ts` (`tests/test_structure.py` compares them; no `;` or apostrophes in the comments of that union, its regex stops there).
2. Teach `web/src/lib/renderers/views.ts` its rows × values for the selection (`rowView`), and the kind sets (`PER_HEAD`, `PER_CELL`, `PER_TOKEN`, `ROW_ATTENTION`); then renderers, breakdown math and row dialog read it for free.
3. Map it in `renderers/index.ts` to an existing renderer if one fits (`RowMatrix` / `HeadMatrix` show any `rowView`; `RowAttention` any attention whose rows are table rows), else a **generic** renderer named for the shape (both modes: row-aligned flow column via `RowStrips`, enlarged dialog via `Heatmap`). Renderers derive their selection as primitives (`$derived(ctx.cell)`) so a hover doesn't redraw heatmaps.
4. A new section role needs `SECTION_ROLES` / `SectionRole` and a `SECTION_VIEW` entry; a per-model layout is the last resort, discuss it first.

Look at the result in the browser (a throwaway Playwright spec that screenshots `?model=<name>` into the scratchpad), then write the e2e tests: `tests/models.e2e.ts` (switching, pagers), `tests/encoder.e2e.ts` (cell / token selection, dialogs) are the patterns.

## Regression models

The app supports regression end to end since TabICLv2; a new regressor should need no frontend code.

- **Graph inputs**: `x`, `y` bound as `targets` (the raw target per row, NaN = unknown; test rows' targets only feed the metrics), `train_size`. No `num_classes`. Make the graph **ignore unknown targets** (`torch.where(y.isnan(), 0, y)` before any embedding): the plot runs grid points with NaN targets, and `NaN * 0` is still NaN in a mask.
- **Target scaling in the graph**: if upstream standardizes y (most do), do it inside the graph with the train rows' statistics (a `TargetScaler` module with hook points, a `preprocess_target` stage of kind `target_values`) and map the output back to target units there. Test the scaling against upstream's scaler.
- **Readout**: `tfm_viz/exporters/readout.py` `regression_readout(prefix, raw, y, train_size, mean, scale, num_quantiles)` gives `{prefix}_quantiles` (sorted, target units), `_mean` (ŷ), `_median`, `_lower` / `_upper` (`INTERVAL` 10% / 90%), `_r2`, `_rmse` (`REGRESSION_SUFFIXES`). Use it for the final decoder and every lens layer, so the frontend finds them by name. A model with another output form (a bar distribution, a Gaussian) needs its own readout that still produces these keys; check the median and interval against upstream's own (TabICLv2's spline inverse CDF equals the sorted quantiles at those levels exactly).
- **Structure**: `task: "regression"`, the Prediction stage of kind `quantiles` (or `target_values` for a point prediction only; then the frontend needs the interval keys to be optional), `final` / `logit_lens` with `LENS_KEYS["regression"]`, no `max_classes`.
- **Reference fixture**: run upstream's regressor estimator (its `predict` with the mean, median and quantile options) and store the quantiles, mean, median, interval and the target scaler's mean / scale per member; compare in scaled units for the model and in target units (`atol · scale`) for the readout.
- **Datasets**: regression datasets are spec files with `task: "regression"` (`datasets/diabetes.json`, `sine.json`, `linear_reg.json`); the dataset dropdown and both dataset dialogs follow the app's task. Keep at least one one-feature dataset (the plot's curve) and one real one.
- **Tests**: R² / RMSE against sklearn, monotone quantiles, mean = average of the quantiles, NaN metrics without known test targets, grid chunks give the same ŷ (`test_graph_test_rows_in_chunks` compares `_mean`).

## 5. Paper check

`docs/<model>_paper_check.md`: every architecture claim of the paper (or blog + figure) → where the app shows it → status (shown / checked by `test_claim_…` / differs / not shown, with the reason) → what was fixed while checking → TODOs. Measure claims on the exported graph where possible (label embedding only on context rows, temperature ∝ log n, which tokens skip a block, …). Kumo's check found a display problem (scores with large per-row offsets saturating the shared color scale → per-row colors) and a blog-vs-code difference (missing values are imputed).

## 6. Docs

A "<Model> specifics" section in `CLAUDE.md` (config, checkpoint and its quirks, upstream pin, preprocessing member, hook points / output names, probes or lens, tolerances, output size and cap, TODOs), commands, layout entries for new files; the NOTICE's list of changes. Update this skill with whatever the next model taught.

## Gotchas collected so far

From TabICLv2:
- Python branches on traced values freeze into the graph: `round(tensor)`, `ddof = 1 if n > 1 else 0`, `if mask.any()`. Pass such numbers in as Python constants (the quantile count) or compute them with tensor ops (`torch.where` on a tensor ddof). Test ONNX at a train size and feature count where the branch goes the other way.
- A reference fixture with every per-head map of every block was 23 MB; keep per-head maps of the first block only and drop what another test already covers (kept: 14.5 MB per variant).
- Upstream may compute placeholder slots you never show (TabICLv2's CLS placeholder columns get the label embedding added, then are overwritten): don't port them, and drop them from the fixture's maps (slice on the right axis: a wrong reshape gave an empty array, not an error).
- A filter over output names (`"_probs" in name`) also catches attention maps; match exact suffixes.
- Reference preprocessing in float64 can differ from upstream by one ulp through summation order: 2e-6, with the reason in the test.
- The generic ONNX check tolerance can be too tight for a deep pre-norm stream: measure the drift, set `check_tolerance`.
- Re-check the frontend's row dialog with the new model's breakdowns: TabICLv2 exposed that the Q / K / V dialog never listed breakdown steps (fixed for all models) and that a shared norm made a K / V "Norm" step redundant (dropped from the export).

- The traced graph silently specializes to the sample: test ONNX with other feature counts (see step 2).
- Upstream inference paths write in place: clone in forward hooks.
- A PyPI release can lag the repository: diff before pinning.
- Exporting every hook point can be hundreds of MB per run: measure first.
- Per-row tensors need batch dims on every hook, including scalars per head.
- Upstream may compute only the test rows in the last layer: run all rows and compare the test rows.
- Breakdowns can mix kinds (per-row and per-head steps): `BreakdownMath` reads each through `rowValues`.
- A stage with both a breakdown and an attention view: the stage dialog shows the attention first.
- Switching models: drop results / errors of runs from the previous model and overlapping loads in the worker (`App.selectModel`, `engine/worker.ts`).
