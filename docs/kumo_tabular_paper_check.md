# Kumo Tabular: the visualized forward pass against the paper

Kumo Tabular has no arXiv paper. The reference is the Hugging Face blog post
["NVIDIA Kumo Tabular Sets a New Accuracy-Efficiency Frontier for Tabular Prediction"](https://huggingface.co/blog/nvidia/kumo-tabular)
(2026-09-29, section "How Kumo Tabular Works") and the architecture figure of the upstream docs
(`docs/source/images/kumo_tabular.svg` in NVIDIA/structured-data-models, commit 30564cd). The app shows
the **small classifier** (HF `nvidia/Kumo-Tabular` v1.0.1): 4 encoder layers × 4 heads, 128 inducing
points, 4 readout tokens, 12 ICL layers × 8 heads.

Status: **shown** = a flow column, dialog or breakdown shows it; **checked** = a test asserts it on the
exported graph (`tests/test_kumo_tabular.py`, test name given); **differs** = the app or the code does
something else than the text says; **not shown** = out of scope, with the reason.

## Cell embedding

| Claim | Where in the app | Status |
|---|---|---|
| "A group of cells becomes a token." Figure: shifted group *j, j+1, j+3* | Cell embedding → Cell tokens; the cell pager names each cell's features ("Cell 2 / 4 · sepal width, petal length, sepal length"); a feature header click selects its cell | shown, checked (`test_graph_cell_features`) |
| "Numerical and categorical values pass through Fourier features, sines and cosines of learned frequencies, with separate weights for each type" | Cell tokens formula `Σ_g W · [sin(x_g·f_g), cos(x_g·f_g)] + b + …` | shown for numerical columns only: the app's datasets have no categorical columns (text columns are excluded on import), so the categorical frequencies and weights are loaded but never used |
| "Missing values need no imputation and are treated specially." Figure: "NaN → column mean, then flagged by the mask" | Cell tokens formula `NaN → the column's train mean; … + W_nan · missing_g` | **differs (blog vs code)**: the code imputes the train-row column mean and adds a learned missingness projection, as the figure says; the app follows the code |
| "Every token in the context receives a label embedding" | Cell embedding → + Label (train rows only) | shown, checked (`test_claim_label_embedding_on_context_cells`) |
| (not in the text) a second label embedding is added to the row vectors before the ICL transformer | Row embedding → + Label | shown; the blog mentions only the first one |

## Row embedding (encoder)

| Claim | Where in the app | Status |
|---|---|---|
| "Alternating two kinds of attention multiple times" (figure: K times) | Compression layer 1 … 4 pager (the encoder, Compression Module), each with the parts Column attention and Row attention | shown |
| "Column attention looks down a single column … via induced self-attention. Its cost therefore grows linearly with the number of rows." | Column attention, per cell: the flow shows the rows × rows rollout through the inducing points (`encoder_{e}_col_attention`, head-averaged; arrows from the cell's strips, ribbons on); its dialog folds in the real maps: Inducing points ← rows (128 points attend to the train rows), Rows ← inducing points (every row attends to the 128 updated points), the updated points | shown; the linear cost follows from the 128 fixed inducing points (not measured) |
| Only context rows are keys of column attention (figure: "context rows only") | Column attention matrix: test-row key columns are 0 and shaded; Inducing points ← rows: test rows are empty (no keys); `test_graph_column_attention_rollout` | shown |
| "Row attention looks across the tokens of a single row … with rotary positions to tell columns apart" | Row attention → Token attention: the pinned row's token × token matrix of the selected head, level with that row, arrows from the row's token sub-strips (selected query and every key); dialog: strips of the selected token over every row's tokens, the pinned row's matrix; breakdown: Query + RoPE, Key + RoPE | shown |
| Figure: learned query gate, optional (row attention only) | Token attention breakdown: Gate `1 + tanh(g(q))` | shown |
| "Four learnable [CLS] tokens join each row and act as the final readout of a row" | Token headers: CLS 1 … 4, then the cells; Row embedding → Row vector `concat(RMSNorm(readout tokens))` | shown |
| Figure: "[CLS] skip column attention" | Tokens stage `[readout tokens, cells]` after the column block | shown, checked (`test_claim_cls_tokens_skip_column_attention`) |
| Figure: "Row attn K: read-out, queries: [CLS] only" | Compression layer 4: cell tokens show "readouts only" | shown, checked (`test_claim_last_row_attention_reads_out_cls_only`) |
| "After this row compression, the cost of the final stage no longer depends on the number of columns" | the ICL layers work on one 512-d vector per row | shown |

## In-context learning

| Claim | Where in the app | Status |
|---|---|---|
| "Context rows attend to each other, while query rows attend to context rows only" | ICL layer → Attention matrix: test-row key columns shaded, probabilities 0 | shown, checked (`test_attention_maps`) |
| "Each prediction therefore depends only on the context and on the row itself" | — | checked (`test_test_rows_are_independent`) |
| "Its keys and values are computed once and can be reused for follow-up predictions" (KV cache) | — | not shown: the app runs one forward pass per input; the cache is an inference optimization with the same result |
| "Query rows utilize Test-GQA" | — | not in this model: only the medium and large checkpoints use grouped-query attention for test rows (upstream `num_icl_key_value_heads_for_query`); small uses plain multi-head attention |
| "A head turns each query row into class probabilities … and 999 quantiles for regression" | Prediction (`softmax(head(RMSNorm(x)))`), logit lens | shown for classification; regression is not exported (the app is classification only) |

## Length-aware attention temperature

| Claim | Where in the app | Status |
|---|---|---|
| "Scales every query by a temperature that grows with the logarithm of the number of keys, with a coefficient learned separately for each attention head" | Breakdown of the ICL Query and of the token / inducing attention: Length scale `a_h · log n` per head | shown, checked (`test_claim_length_aware_temperature`: the ratio between 50 and 20 train rows is log 50 / log 20; row attention uses log(4 + cells)) |
| (not in the text) the scale applies to the ICL attention, the inducing step and the row attention, not to the rows-over-points step | the Rows ← inducing points breakdown has no length scale | shown |
| "The result is attention that stays sharp as tables grow" | — | not checked: the app's tables have at most 100 rows |

## Outside the forward pass

| Claim | Status |
|---|---|
| Preprocessing and ensembling of the library | the graph runs ensemble member 0 of the default recipe (drop constant columns, standardize, clip ±100, ClipSigma(4, log)) without its random augmentations (sign flips, column shuffling, class shift) and without averaging members |
| "A single forward pass covers up to 10 classes", ECOC beyond | the app accepts at most 10 classes (`limits.max_classes`) |
| Pretraining on SCM-generated tables, the three training stages, benchmarks | out of scope |

## Fixed while checking

- **Scores colored per query row.** The length scale multiplies every query by `a_h · log n`, so in early
  ICL layers whole query rows carry large offsets (layer 1: scores 42 … 144, but only ~7 apart within a
  row). On one shared color scale the Q K matrix was an almost uniform block. The softmax ignores a row's
  common offset, so the scores matrix (and a scores term in the row dialog) is now colored per query row,
  from its lowest to its highest score over the train keys; tooltips keep the raw values. This applies to
  every model (`web/src/lib/viz/domain.ts` `rowScaled`).
- **Missing values.** The Cell tokens formula now says that NaN is replaced by the column's train mean
  before the Fourier features (the code and the figure; the blog says "no imputation").

## TODO

- **Trained per-layer probes.** The logit lens applies the model's own final head to every ICL layer
  (`logit_lens.source = "final_head"`, labelled "lens" in the app). Probes trained per layer, as
  is_one_layer_enough did for TabPFN v1, would show what each layer encodes rather than what the final
  head reads from it.
- **Medium / large checkpoints** would show Test-GQA (2 key/value heads for the test rows' queries) and
  24 ICL layers; the per-run outputs grow accordingly (see the 12-feature cap of the small model).
- **Categorical columns** would need the categorical cell path (frequencies and weights are in the graph's
  weights, unused) and a dataset format with categorical features.
