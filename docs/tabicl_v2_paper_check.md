# TabICLv2: the visualized forward pass against the paper

The reference is the paper **"TabICLv2"** ([arXiv 2602.11139](https://arxiv.org/abs/2602.11139), v2, read
from the HTML version): Sec. 3 (architecture), Sec. 6 (inference setup), Sec. 8 (limitations), Appendix A
(A.1 feature grouping, A.2 embedding details, A.4 and Table A.1 hyperparameters), Appendix H (inference
efficiency). Sec. 4 (pretraining), Sec. 5 (prior) and the benchmarks are out of scope.

The app shows the two released checkpoints of `soda-inria/tabicl` 2.2.0 (HF `jingang/TabICL`):
`tabicl-classifier-v2-20260212.ckpt` and `tabicl-regressor-v2-20260212.ckpt`. Both have 3 column blocks
(128 inducing points), 3 row blocks, 4 CLS tokens and 12 ICL layers, with 8 heads everywhere.

Status:
- **shown**: a flow column, dialog or breakdown shows it.
- **checked**: a test asserts it on the model or the exported graph (`tests/test_tabicl_v2.py`, test
  name given).
- **differs**: the app or the code does something other than what the paper says.
- **not shown**: out of scope, with the reason.

## Sizes

| Claim | Where in the app | Status |
|---|---|---|
| Table A.1: TFcol 3 layers, 128 inducing vectors, d = 128; TFrow 3 layers, d = 128, 4 [CLS]; TFicl 12 layers, d = 512; FFN expansion 2×; GELU | Compression layer · columns (pager 1 … 3), Compression layer · rows (pager 1 … 3), ICL layer (pager 1 … 12); the MLP formulas `GELU(LN(h) W₁) W₂` | shown, checked (`test_claim_sizes`) |
| Sec. 7: the official checkpoint "uses 8 instead of 4 attention heads in TFcol and TFicl" | head pager 1 … 8 in every attention part | shown, checked (`test_claim_sizes`): TFrow has 8 heads too |
| Prediction head: a 2-layer MLP, hidden 1024, output 10 (classification) or 999 (regression) | Prediction formula `decoder(LN(x))`; the row dialog's decoder box | shown, checked (`test_claim_sizes`) |
| Sec. 3: "placing it around 28M parameters" | — | checked (`test_claim_sizes`): 27.6 M (classifier), 28.5 M (regressor) |
| Sec. A.4: "We train separate checkpoints for classification and regression tasks" | Task picker: TabICLv2 under Classification and under Regression, two exports (`tabicl_v2_classifier`, `tabicl_v2_regressor`) | shown |

## Column-wise embedding

| Claim | Where in the app | Status |
|---|---|---|
| Sec. 3: "the j-th group contains columns at positions (j, j+1, j+3) mod m", embedded by one shared Lin: R³ → R^d | Cell embedding → Cell tokens `W [x_{c+1}, x_{c+2}, x_{c+4}] + b`; the cell headers name each cell's features ("x₂x₃x₁") | shown, checked (`test_claim_feature_groups`, `test_graph_cell_features`); **differs in numbering only**: the code's cell c is the paper's group j = c + 1, which gives the same m groups with the members in the same order |
| Sec. 3: "for tables with at least 7 columns, no pair of columns appears together in more than one group" | — | checked (`test_claim_no_repeated_pairs_from_seven_columns`) for 7 to 12 columns (the app's limit); with 6 columns a pair repeats |
| Sec. 3: a set transformer TFcol applied to each column, with inducing points (ISAB) | Compression layer · columns → Column attention per cell: the rows × rows rollout through the 128 points; its dialog folds in Inducing points ← rows, Rows ← inducing points and the updated points | shown, checked (`test_graph_column_attention_rollout`) |
| Sec. 3: target-aware embedding: for training rows, E2 = E1 + Embed_TAE(y), added "to all features"; Embed_TAE is "a linear layer for regression or a learnable lookup table for classification" | Cell embedding → + Label: `onehot(y) W_y + b_y` (classifier), `ỹ w_y + b_y` (regressor), train rows only | shown, checked (`test_claim_target_embedding_on_train_rows`): zero on test rows, the same vector on every cell of a row, one vector per class, affine in the standardized target |
| Sec. 3, Fig. 2: QASSMax is applied "to the part of TFcol where inducing points aggregate input information" | Inducing points ← rows breakdown: Length scale `s(log n_train)`, Query modulation `1 + tanh(g(q))`, Scaled query | shown, checked (`test_claim_qassmax`): only the first attention of each ISAB block has it, not Rows ← inducing points |
| (not in the paper) upstream adds the label embedding in place to its 4 CLS placeholder columns too, before the column blocks overwrite them | — | not shown: it has no effect on any output; the port leaves those columns out (`tfm_tabicl_v2/model.py`) |

## Row-wise interaction

| Claim | Where in the app | Status |
|---|---|---|
| Sec. 3 / A.2: "a transformer TFrow with [CLS] tokens to collapse feature embeddings per row into a single vector"; four learnable [CLS] tokens are prepended to each row | Compression layer · rows → Tokens `[CLS₁ … CLS₄, cells]`; token headers CLS 1 … 4, then the cells | shown, checked (`test_claim_row_interaction`) |
| App. A.2: TFrow uses RoPE | Token attention breakdown: Query + RoPE, Key + RoPE (position = token index) | shown, checked (`test_claim_row_interaction`) |
| App. H.1: only the [CLS] tokens are queries in the final block | Compression layer 3 · rows: the token matrix has 4 query rows; a cell token is a key only (note in the flow) | shown, checked (`test_claim_row_interaction`) |
| App. A.2: the [CLS] outputs are concatenated into a 4d = 512 row embedding | Row embedding → Row vector `concat LN(CLS_t)` | shown, checked (`test_claim_row_interaction`); the code applies an output LayerNorm before concatenating, which the paper doesn't mention |
| QASSMax is used in TFicl and in TFcol's inducing step only (Sec. 3) | the token attention breakdown has no length scale | shown, checked (`test_claim_qassmax`) |

## Dataset-wise in-context learning

| Claim | Where in the app | Status |
|---|---|---|
| Sec. 3: "test samples attend to training samples for prediction" | ICL layer → Attention matrix: test-row key columns are shaded and 0 | shown, checked (`test_claim_test_rows_attend_to_train_rows`, `test_test_rows_are_independent`) |
| Sec. A.4: the ICL stage adds its own target embedding (a lookup table for 10 classes, a linear layer for regression) to the training rows | Row embedding → + Label `onehot(y) W'_y + b_y` / `ỹ w'_y + b_y` | shown, checked (`test_claim_target_embedding_on_train_rows`) |
| Sec. 3: QASSMax `q̃ = q · MLP_base(log n) · (1 + tanh(MLP_gate(q)))`, n = the size of the training set, MLP_base: R → R^(H × d_head), MLP_gate: R^(d_head) → R^(d_head), "two-layer MLPs with 64 hidden neurons", gate "bounded … in (0, 2)" | ICL layer → Query breakdown: Norm → Projection → Length scale (one scale per channel and head, a heads × channels map) → Query modulation → Q̃ | shown, checked (`test_claim_qassmax`): the length scale equals `MLP_base(log n)` for 50 and 20 train rows and changes with n; the modulation lies in (0, 2); q̃ = q_proj · scale · modulation |
| Sec. A.4: "pre-norm layer normalization with learnable weights and biases"; Table A.1: no LayerNorm bias for regression | the `LN(·)` steps before every attention and MLP | shown, checked (`test_claim_norms`, `test_regressor_has_bias_free_norms`) |
| Sec. 4.2: "can natively handle million-scale tables" (QASSMax keeps attention sharp as n grows) | — | not checked: the app's tables have at most 100 rows |

## Output

| Claim | Where in the app | Status |
|---|---|---|
| Sec. 3: "pretrained with up to 10 classes"; hierarchical classification and mixed-radix ensembling of TFcol for more | — | not in this port: the app accepts at most 10 classes (`limits.max_classes`), and the port drops the hierarchical and mixed-radix paths |
| Sec. 3: regression "predicts 999 quantiles at probability levels α ∈ {0.001, …, 0.999}"; monotone "via sorting (the default)" | Prediction (`sort(decoder(LN(x))) · σ_y + μ_y`), the prediction column's interval per row, the row dialog's predicted distribution (the quantile curve) | shown, checked (`test_claim_quantile_regression`) |
| Sec. 3: "for point estimation we simply average the predicted quantiles" | ŷ in the input table, the prediction column's tick, the verdict "ŷ = … the mean of the quantiles" | shown, checked (`test_claim_quantile_regression`, `test_regressor_graph_from_raw_features`) |
| (not in the paper) median and prediction intervals | the verdict's median and 10–90% interval, the band in the prediction column, logit lens and plot | shown: they are the sorted quantiles at α = 0.5, 0.1 and 0.9, which equal upstream's spline inverse CDF exactly at these levels (`test_claim_quantile_regression`) |
| Sec. 3: isotonic regression, parametric exponential tails, closed-form PDF / CDF / moments | — | not shown: options of upstream's distribution helper; `predict()` uses the sorted quantiles |
| (not in the paper) the classifier's softmax temperature 0.9 | Prediction formula `softmax(decoder(LN(x)) / 0.9)` | shown: upstream's default `softmax_temperature` |
| (not in the paper) a logit lens | L1 … L12 · Out column, the navigator, the plot's layer pager: the final LayerNorm and decoder applied to every ICL layer (labelled "lens") | shown: an untrained readout (see TODO) |

## Outside the forward pass

| Claim | Status |
|---|---|
| Sec. 6: "ensembles predictions using random column/class shuffles and different preprocessors" (8 or 32 estimators in the benchmarks) | the graph runs one member: the 'none' normalization without feature or class shuffles (impute the train mean, drop constant columns, standardize, two-stage 4σ outlier soft clip), and no averaging over members. The 'power' (Yeo-Johnson) member can't be expressed in ONNX |
| Sec. 8: "Missing values are currently imputed by the mean" | shown: Preprocessing → Impute (`x ← x̄_train` where missing); NaN cells are allowed in every dataset (CSV import, the formula creator's "Extra missing") |
| (not in the paper) the regression target is standardized with the train rows' mean and std, and the quantiles are mapped back | shown: Preprocessing → Standardize target; Prediction `· σ_y + μ_y` |
| Sec. 4.2 / App. H.2: CPU and disk offloading, batch-size estimation, KV caching | not shown: memory plumbing with the same results |
| Pretraining (stages, Muon), the prior, benchmarks | out of scope |

## Fixed while checking

Nothing needed fixing: every architecture claim the app shows matches the exported graph. The checks
surfaced two differences, now documented above:
- **Cell numbering:** the code numbers the cells from j = c + 1. The app names cells by their features, so
  both numberings show the same groups.
- **CLS placeholder columns:** upstream adds the label embedding to its CLS placeholder columns, which
  changes no output.

## TODO

- **Trained per-layer probes.** The logit lens applies the model's own final LayerNorm and decoder to every
  ICL layer (`logit_lens.source = "final_head"`, labelled "lens"). Probes trained per layer would show
  what each layer encodes rather than what the final head reads from it, for classification and for
  regression.
- **More than 10 classes** would need the mixed-radix TFcol ensembles and hierarchical classification, and
  a structure that shows several TFcol passes per input.
- **Ensembling** (several preprocessors, shuffles, averaged predictions) is outside the graph; showing it
  would need one export per member, or a batch axis of members.
