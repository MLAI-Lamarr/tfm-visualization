"""What each section of a model's forward pass does, in plain words, and where its source says so: the texts
of the web app's guided tour (one step per section). `explain(structure, model)` copies them into a
structure spec; `validate_explanations()` (tfm_viz/structure.py) requires one for every section.

Section numbers are those of the arXiv HTML versions (TabPFN: 2207.01848v6, TabICLv2: 2602.11139v2).
Kumo Tabular has no paper: its references are the Hugging Face blog post, the upstream architecture figure
and the upstream code. A run-in heading (an unnumbered bold paragraph title) is quoted after its section.
"""

TABPFN_PAPER = "https://arxiv.org/abs/2207.01848"
TABICL_PAPER = "https://arxiv.org/abs/2602.11139"
KUMO_BLOG = "https://huggingface.co/blog/nvidia/kumo-tabular"
SDM = "https://github.com/NVIDIA/structured-data-models/tree/30564cd"
LOGIT_LENS = {"source": "code", "label": "Is One Layer Enough? (ICML 2026): tabular logit lens",
              "url": "https://github.com/amirbalef/is_one_layer_enough"}


def ref(source: str, label: str, url: str) -> dict:
    return {"source": source, "label": label, "url": url}


def tabpfn(label: str) -> dict:
    return ref("paper", f"TabPFN {label}", TABPFN_PAPER)


def tabicl(label: str) -> dict:
    return ref("paper", f"TabICLv2 {label}", TABICL_PAPER)


KUMO_HOW = ref("blog", "Kumo Tabular blog: “How Kumo Tabular Works”", KUMO_BLOG)
KUMO_FIGURE = ref("code", "Kumo Tabular architecture figure", f"{SDM}/docs/source/images/kumo_tabular.svg")

# One-line summary per model (the tour's model step), then {section id: (explanation, references)}
SUMMARIES = {
    "tabpfn_v1": "The original prior-fitted network (2022): one 512-d vector per row, 12 transformer layers over "
                 "the rows, trained only on synthetic datasets.",
    "kumo_tabular": "NVIDIA's model (2026): cells of 3 features are compressed into one vector per row by column "
                    "and row attention, then 12 layers learn in context over the rows.",
    "tabicl_v2_classifier": "TabICLv2 (2026): column embedding through inducing points, row interaction with CLS "
                            "tokens, then 12 in-context layers over the rows; predicts class probabilities.",
    "tabicl_v2_regressor": "TabICLv2 (2026) for regression: the same compression and in-context layers, but the "
                           "head predicts 999 quantiles of the target.",
}

TABPFN = {
    "preprocess": (
        "Before the model sees the table, every feature is standardized with the mean and standard deviation of the "
        "train rows only, constant features are dropped and outliers are soft-clipped. The remaining features are "
        "scaled by 100 / (number of used features) and zero-padded to the model's 100 inputs, so tables of any width "
        "look alike.",
        [tabpfn("App. C.2.1 Preprocessing"), tabpfn("App. E.2 PFN Architecture Adaptations"),
         ref("code", "TabPFN v1: transformer_prediction_interface.py, preprocess_input",
             "https://github.com/PriorLabs/TabPFN/tree/tabpfn_v1")]),
    "embedding": (
        "Each row becomes one token: a linear layer maps its 100 feature values to a 512-d vector. Train rows also "
        "get their label added through a second linear layer; test rows don't, since their label is what the model "
        "has to predict.",
        [tabpfn("§2 Background on PFNs, “Architecture”"), tabpfn("§3 The TabPFN")]),
    "layer": (
        "12 post-norm transformer layers update the row vectors. In attention, every row compares its query with the "
        "keys of the train rows only and mixes their values: train rows attend to each other, test rows read from "
        "the train rows and never from each other. This is in-context learning: the labelled train rows play the role "
        "of training data, inside one forward pass. Add & norm and an MLP follow each attention.",
        [tabpfn("§2 Background on PFNs, “Architecture”, Fig. 1b"), tabpfn("§3 The TabPFN"),
         tabpfn("App. E.1 Transformer Hyperparameters")]),
    "final": (
        "The decoder turns each row's final vector into class logits, and a softmax (temperature 0.8, the upstream "
        "default) gives the class probabilities. They approximate the posterior predictive distribution of the label "
        "given the train rows. The logit lens beside it shows what probes trained on every layer's output would "
        "already predict, so you can see how many layers the prediction actually needs.",
        [tabpfn("§2 Background on PFNs, “The Posterior Predictive Distribution”"), LOGIT_LENS]),
}

KUMO = {
    "preprocess": (
        "Columns that are constant on the train rows are dropped. Each remaining column is standardized with "
        "train statistics, clipped to ±100 and soft-clipped beyond 4 standard deviations of the train inliers. "
        "Missing values stay missing: the cell embedding handles them. This is ensemble member 0 of the upstream "
        "recipe, without its random augmentations.",
        [ref("code", "structured-data-models: sdm/processing (default recipe)", f"{SDM}/sdm/processing")]),
    "cells": (
        "Kumo Tabular works on cells, not whole rows: every feature c forms a group with features c+1 and c+3, and "
        "each group becomes one 128-d token. Its values pass through Fourier features (sines and cosines of learned "
        "frequencies); a missing value is replaced by the train mean and flagged by a learned missingness vector. "
        "Train rows get a label embedding added to every cell.",
        [KUMO_HOW, KUMO_FIGURE]),
    "encoder": (
        "4 encoder layers compress each row's cells into one vector, alternating two attentions. Column attention "
        "looks down one column: 128 inducing points first attend to the train rows, then every row attends to the "
        "points, so the cost grows linearly with the rows. Row attention looks across one row's tokens (4 readout "
        "tokens plus the cells), with rotary positions to tell the columns apart.",
        [KUMO_HOW, KUMO_FIGURE,
         ref("code", "structured-data-models: sdm/models/kumo/tabular", f"{SDM}/sdm/models/kumo/tabular")]),
    "rows": (
        "The 4 readout tokens are the row's summary: each is normalized and they are concatenated into one 512-d row "
        "vector. Train rows get a second label embedding. From here on, the cost no longer depends on the number of "
        "columns.",
        [KUMO_HOW, KUMO_FIGURE]),
    "layer": (
        "12 pre-norm transformer layers over the row vectors do the in-context learning: every row attends to the "
        "train rows only, so test rows learn from the labelled examples in the table. The query is scaled with the "
        "log of the number of train rows, which keeps attention sharp when the context grows.",
        [KUMO_HOW, KUMO_FIGURE]),
    "final": (
        "The final RMSNorm and head turn each row's vector into class probabilities. The lens applies this same "
        "head to every ICL layer's output (untrained, unlike TabPFN's probes) to show how early the prediction "
        "takes shape.",
        [KUMO_HOW, LOGIT_LENS]),
}


def tabicl_texts(task: str) -> dict:
    regression = task == "regression"
    target = "target" if regression else "label"
    final = (
        "The final LayerNorm and a 2-layer MLP decoder predict 999 quantiles of the target (levels 0.001 … 0.999), "
        "trained with the pinball loss. Sorted and turned back into target units, their mean is the prediction and "
        "the 10% and 90% quantiles bound the interval. The lens applies the same head to every ICL layer's output.",
        [tabicl("§3 Architecture, “Quantile predictions for regression”"), tabicl("App. A.4 Model configuration"),
         LOGIT_LENS]) if regression else (
        "The final LayerNorm and a 2-layer MLP decoder turn each row's vector into logits for up to 10 classes; a "
        "softmax (temperature 0.9) gives the probabilities. The lens applies the same head to every ICL layer's "
        "output to show how early the prediction takes shape.",
        [tabicl("App. A.4 Model configuration"), LOGIT_LENS])
    return {
        "preprocess": (
            "Missing values are imputed with the train mean, constant features are dropped, and every feature is "
            "standardized with train statistics and soft-clipped against outliers."
            + (" The target is standardized too, so the model always sees targets of the same scale." if regression
               else ""),
            [tabicl("§8 Limitations (mean imputation)"),
             ref("code", "tabicl 2.2.0: _sklearn/preprocessing.py", "https://github.com/soda-inria/tabicl")]),
        "cells": (
            "Repeated feature grouping: column j is grouped with columns j+1 and j+3, and one shared linear layer maps "
            f"each group of 3 values to a 128-d cell. The {target} is injected early: train rows get a {target} "
            f"embedding added to all their cells ({'a linear layer' if regression else 'a lookup table per class'}).",
            [tabicl("§3 Architecture, “Repeated feature grouping”"),
             tabicl("§3 Architecture, “Target-aware embedding”"), tabicl("App. A.1 Repeated feature grouping")]),
        "columns": (
            "Column-wise embedding: a set transformer runs down each column. 128 inducing points first attend to the "
            "train rows (with the query-aware scalable softmax, which adapts the attention's sharpness to the number "
            "of rows), then every row attends to the updated points. Each cell learns about the distribution of its "
            "column.",
            [tabicl("§3 Architecture, “Compression then ICL”"),
             tabicl("§3 Architecture, “Query-aware scalable softmax”"), tabicl("App. A.2 Compression then ICL")]),
        "rows": (
            "Row-wise interaction: within each row, 4 CLS tokens and the cells attend to each other, with rotary "
            "position embeddings to tell the cells apart. The last block updates only the CLS tokens: they collect "
            "what the row's cells say.",
            [tabicl("§3 Architecture, “Compression then ICL”"), tabicl("App. A.2 Compression then ICL")]),
        "row_vector": (
            f"The 4 CLS tokens are normalized and concatenated into one 512-d vector per row, and train rows get "
            f"their {target} embedded once more. The table is now compressed: one vector per row, whatever the "
            f"number of columns.",
            [tabicl("§3 Architecture, “Compression then ICL”")]),
        "layer": (
            "12 pre-norm transformer layers do the in-context learning over the row vectors: test rows attend to the "
            "train rows for their prediction, train rows to each other. The query is modulated by the query-aware "
            "scalable softmax, which takes the number of train rows into account.",
            [tabicl("§3 Architecture, “Compression then ICL”"),
             tabicl("§3 Architecture, “Query-aware scalable softmax”"), tabicl("App. A.2 Compression then ICL")]),
        "final": final,
    }


TEXTS = {
    "tabpfn_v1": TABPFN,
    "kumo_tabular": KUMO,
    "tabicl_v2_classifier": tabicl_texts("classification"),
    "tabicl_v2_regressor": tabicl_texts("regression"),
}


def explain(structure: dict, model: str) -> dict:
    """The structure with the model's summary and every section's explanation and references (sections without a
    text are left alone: validate_explanations reports them)."""
    texts = TEXTS.get(model, {})
    if model in SUMMARIES:
        structure["summary"] = SUMMARIES[model]
    for section in structure["sections"]:
        if section["id"] in texts:
            section["explanation"], section["references"] = texts[section["id"]]
    return structure
