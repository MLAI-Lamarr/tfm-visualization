---
name: add-model
description: Add a new tabular foundation model (e.g. TabPFN v2, TabICL, Kumo Tabular medium) to tfm-visualization end to end - decisions to settle with the user, scaffold, trimmed model package, upstream parity fixture, full ONNX graph with structure spec, frontend renderers only where a new kind needs one, paper check, docs. Use when the user asks to add, port or support another model.
---

# Add a model

Goal: the new model shows up in the web app with **little or no frontend code**. Everything model-specific lives on the Python side: the ONNX graph exports every number the page shows, and the manifest's structure spec says what the graph computes (sections with a role, stages with the `kind` of their output, the dataflow between them). `web/` decides how each kind and role is shown.

Two worked examples; read the one closer to the new model before writing anything:

| | TabPFN v1 | Kumo Tabular (small) |
|---|---|---|
| shape | post-norm row transformer | cell Fourier embedding → encoder (column attention via 128 inducing points, row attention over [4 readout tokens, cells]) → pre-norm ICL transformer |
| package | `models/tabpfn_v1/` | `models/kumo_tabular/` (`layers.py` generic blocks, `model.py`) |
| exporter | `tfm_viz/exporters/tabpfn_v1.py` (hand-written output lists) | `tfm_viz/exporters/kumo_tabular.py` (`HOOKS` table: name, hook point, axes, layout) |
| reference | `scripts/make_reference.py` (paper repo by path) | `scripts/make_reference_kumo_tabular.py` (upstream pinned in the `reference` group) |
| tests | `tests/test_tabpfn_v1.py` | `tests/test_kumo_tabular.py` (incl. `test_claim_*` for the paper) |
| probes | trained per layer (`logit_lens.source = "trained"`) | none: the model's own head per layer (`"final_head"`) |
| paper check | — | `docs/kumo_tabular_paper_check.md` |

## Ground rules

- **No computation in `web/`.** Preprocessing, post-processing (temperature, class slicing, softmax), probe decoding, predictions, accuracy, even which features a cell groups: graph outputs. Display-only exceptions: color domains (`viz/domain.ts`).
- **Trimmed copy, not a dependency.** Only the branches the released checkpoint uses; module and parameter names match upstream so `load_state_dict(strict=True)` works; non-architecture keys go through an explicit `IGNORED_KEYS`. Every file starts with a "Modified from ..." header; the package carries the upstream `LICENSE` and a `NOTICE` (copyright, source commit, changes, third-party notices the ported files carry, where the weights come from and their license).
- **Parity first.** Nothing is done until the trimmed model matches the upstream code (1e-4) and ONNX matches torch.
- **Work in steps, ask between them.** The user wants approval before each step and a commit after it: one title line, Conventional Commits (`feat(<model>): …`), no body, no Claude trailer; on a feature branch.

## 0. Settle the decisions with the user first

Explore the upstream code (clone it into the scratchpad), then ask one question at a time (the grill-me way); each answer changes the work:

1. **Checkpoint**: which size / variant (the browser downloads the whole ONNX file: ~100 MB works, ~250 MB is heavy, ~850 MB is out); classifier only (the app is classification only).
2. **Upstream reference**: a pinned commit or release in the `reference` dependency group of the root `pyproject.toml`. Check that a PyPI release really contains the code you read (`diff` the wheel against the repo): Kumo's 0.2.1 had an older recipe, so it is pinned to a git commit.
3. **Depth per block**: what each block's tensors look like (per row? per cell / feature group? per token of a row? learned points?). Show everything, outputs only, or a black box. Kumo: everything, built as generic kinds for later models.
4. **Modules**: which sections form the Input / Compression (optional: a separate block before the ICL layers turning a row's cells into one vector) / ICL / Output modules, and each module's one-sentence description for this model. Per-layer sections are titled "<module name> layer" (validated).
5. **Navigation**: one layer pager per per-layer section (`layers.count`); which selections the new axes need (cell pager, token pager, head pager) and whether a table click selects them.
6. **Norm placement**: post-norm → `add_norm` (+ `add_norm_breakdown()`, needs mean/std/normalized outputs); pre-norm → `residual_add`, the pre-norms are breakdown steps.
7. **Q/K shown**: the projection or what enters q·kᵀ (after RoPE, QK-norm, temperature, gate)? Kumo: the final q̃/k̃, every step a breakdown output.
8. **Probes / logit lens**: trained probes (only v1 has them), the model's own head applied per layer (`final_head`, label it honestly and note a TODO), or none (the frontend hides the lens without `logit_lens`).
9. **Preprocessing in the graph**: which ensemble member, which random augmentations are left out; float32 in the graph (check the drift against upstream's float64).
10. **Output budget**: per-run outputs live in the browser (v1 ~20 MB, Kumo 48–131 MB). Measure (`scripts/output_size.py`) and agree on the cap (`limits.max_features`) and which intermediates to drop.
11. **Model picker**: already there (`?model=`); the registry order decides the default.
12. **Paper check**: what the reference is (a paper, or a blog post + figure) and the deliverable (`docs/<model>_paper_check.md`).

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
- **Measure, then curate**: `uv run python scripts/output_size.py --model <name> --rows 100 --features <cap>`. Drop MLP hidden layers, sides of the computation that aren't rows, duplicated tensors; keep what a flow column, dialog or breakdown names. Exporting every Kumo hook was 385 MB per run.
- **Structure spec** (schema: `tfm_viz/structure.py` docstring): sections in forward-pass order with `role` and `module` (plus the top-level `modules` descriptions); per-layer sections carry `layers: {count, heads}`; token sections `tokens: {readout}`; `logit_lens: {section, source, probs, accuracy}`; `cells: {section, features, count}` for models with one token per feature group. Use `attention_stages(prefix, q=…, k=…, breakdowns=…)` for an attention over rows, `add_norm_breakdown()` for post-norm, `residual_add` for pre-norm. Pick the kind by what the tensor *is*:
  - per row: `row_vectors` (rows, batch, dim), `class_probs`, `feature_mask` (batch, features);
  - per head: `query` / `key` / `value`, `attention_scores` {query, key}, `attention_probs` {scores}, `attention_context` {probs, value}, `head_vectors`, `head_scalars` (batch, heads);
  - cells / tokens / learned points: `cell_vectors`, `cell_head_vectors`, `token_vectors`, `token_head_vectors`, `token_attention`, `point_vectors`, `point_head_vectors`, `point_row_attention`, `row_point_attention`, `induced_attention` (rows × rows rollout through the points, an operation kind {to_points, from_points});
  - residuals: `add_norm` {x, sublayer} (post-norm), `residual_add` {x, sublayer} (pre-norm, the shape of x).
  Formulas are LaTeX (KaTeX, inline, no `$`; words in `\text{}`; Python raw strings), short operations like `r"\tilde{Q} = \operatorname{RMSNorm}(x W_Q) \cdot a_h \log n"`, never weight values; `web/src/lib/formulas.test.ts` typesets every published formula after `publish_web.py`.
- **Check**: `uv run python scripts/export_onnx.py --model <name> --check` (validates the structure); ONNX-vs-torch tests (`tests/onnx_parity.py`) at **row, feature and batch counts other than the sample's**, with dropped columns and NaNs. Kumo needed `3e-4 + 3e-5·max|t|` (per-head RMSNorm rescales drift in late keys) and probabilities within 1e-4; measure before loosening, and say why in the test.

## 4. Frontend (one or two steps)

```bash
uv run python scripts/publish_web.py
cd web && npm run check && npm run test:unit && npm run test:e2e
```

What works without frontend code: the model picker, one pager per per-layer section, the head / cell / token pagers (from the kinds in a part), residual arcs (any stage with an `x` input), the Q·K·V column, scores and attention matrices with arrows and ribbons, breakdown tables, the row dialog, the logit lens (wording by `source`), feature / class limits.

Only for a **new kind** (a tensor no renderer can show):
1. Add it to `KINDS` in `tfm_viz/structure.py` and to `Kind` in `web/src/lib/types.ts` (`tests/test_structure.py` compares them; no `;` or apostrophes in the comments of that union, its regex stops there).
2. Teach `web/src/lib/renderers/views.ts` its rows × values for the selection (`rowView`), and the kind sets (`PER_HEAD`, `PER_CELL`, `PER_TOKEN`, `ROW_ATTENTION`); then renderers, breakdown math and row dialog read it for free.
3. Map it in `renderers/index.ts` to an existing renderer if one fits (`RowMatrix` / `HeadMatrix` show any `rowView`; `RowAttention` any attention whose rows are table rows), else a **generic** renderer named for the shape (both modes: row-aligned flow column via `RowStrips`, enlarged dialog via `Heatmap`). Renderers derive their selection as primitives (`$derived(ctx.cell)`) so a hover doesn't redraw heatmaps.
4. A new section role needs `SECTION_ROLES` / `SectionRole` and a `SECTION_VIEW` entry; a per-model layout is the last resort, discuss it first.

Look at the result in the browser (a throwaway Playwright spec that screenshots `?model=<name>` into the scratchpad), then write the e2e tests: `tests/models.e2e.ts` (switching, pagers), `tests/encoder.e2e.ts` (cell / token selection, dialogs) are the patterns.

## 5. Paper check

`docs/<model>_paper_check.md`: every architecture claim of the paper (or blog + figure) → where the app shows it → status (shown / checked by `test_claim_…` / differs / not shown, with the reason) → what was fixed while checking → TODOs. Measure claims on the exported graph where possible (label embedding only on context rows, temperature ∝ log n, which tokens skip a block, …). Kumo's check found a display problem (scores with large per-row offsets saturating the shared color scale → per-row colors) and a blog-vs-code difference (missing values are imputed).

## 6. Docs

A "<Model> specifics" section in `CLAUDE.md` (config, checkpoint and its quirks, upstream pin, preprocessing member, hook points / output names, probes or lens, tolerances, output size and cap, TODOs), commands, layout entries for new files; the NOTICE's list of changes. Update this skill with whatever the next model taught.

## Gotchas collected so far

- The traced graph silently specializes to the sample: test ONNX with other feature counts (see step 2).
- Upstream inference paths write in place: clone in forward hooks.
- A PyPI release can lag the repository: diff before pinning.
- Exporting every hook point can be hundreds of MB per run: measure first.
- Per-row tensors need batch dims on every hook, including scalars per head.
- Upstream may compute only the test rows in the last layer: run all rows and compare the test rows.
- Breakdowns can mix kinds (per-row and per-head steps): `BreakdownMath` reads each through `rowValues`.
- A stage with both a breakdown and an attention view: the stage dialog shows the attention first.
- Switching models: drop results / errors of runs from the previous model and overlapping loads in the worker (`App.selectModel`, `engine/worker.ts`).
