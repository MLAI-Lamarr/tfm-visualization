"""The structure spec: what a model's ONNX graph computes, in forward-pass order. Each exporter
writes one into manifest.json under "structure". It describes the graph, not the page: every
stage names its output's `kind` (what the tensor is), and the web frontend decides how each kind
and each section role is shown (web/src/lib/renderers/index.ts, web/src/lib/view.ts).

    {
      "task":       "classification" | "regression"  # TASKS; decides the keys of final and logit_lens
      "inputs":     {graph input: binding}  # what each input means; bindings in INPUT_BINDINGS
      "limits":     {"max_features": int, "max_classes": int}  # max_features <= MAX_FEATURES;
                                            # max_classes: classification only
      "final":      {key: output}           # FINAL_KEYS[task], e.g. {"probs", "pred", "accuracy"}
      "logit_lens": {"section", "source", key: output}  # optional: a readout per layer of a per-layer
                                            # section, LENS_KEYS[task]; source in LENS_SOURCES
      "cells":      {"section", "features", "count"}  # optional: models with one token per feature
                                            # group; features = output (batch, cells, group) int64,
                                            # the original feature index of each group member (-1
                                            # for unused cells), count = output (batch,) valid cells
      "modules":    {module: {"description": str}}  # every module the sections use: what it does
                                            # in this model (the frontend fixes the titles)
      "sections":   [section, ...],
      "summary":    str                     # one line: what the model is (the guided tour's model step)
    }
    section = {"id", "title", "role", "module", "per_layer": bool, "stages": [stage, ...],
               "explanation": str,          # what the section does, in plain words (the guided tour)
               "references": [{"source", "label", "url"}, ...],  # where its source says so; source in
                                                                  # REFERENCE_SOURCES, label e.g. "TabPFN §3"
               # plus, optionally:
               "layers": {"count": int, "heads": int},  # per-layer sections: their layer count and
                                                        # the heads of their per-head stages
               "tokens": {"readout": int}}              # token sections: the first `readout`
                                                        # tokens are readout tokens, then the cells
    stage = {"id", "title", "output", "kind", "formula",  # formula: LaTeX (KaTeX), see below; plus, optionally:
             "inputs": {slot: id},        # what the stage is computed from: an earlier stage of the
                                          # section, or "input" (the section's input); the slots
                                          # are fixed per kind (KINDS)
             "part": str,                 # sub-block of the forward pass (e.g. Attention, MLP);
                                          # consecutive stages with the same part belong together
             "breakdown": [stage, ...]}   # the steps that compute this stage, in order

Sections are the forward pass's blocks, in order; `role` (SECTION_ROLES) says what the block
does, `module` (MODULES) which of the model's modules it belongs to: input (preprocessing and
embedding), compression (an optional block before the ICL layers that turns a row's cells into one
row vector: column and feature attention; feature attention inside every ICL layer stays a part of
the ICL layer), icl (the attention layers over rows) and output (decoding). Modules come in that
order, each in consecutive sections; every one but compression is required. A per-layer section is
titled "<module name> layer" (MODULES), e.g. "ICL layer", or "<module name> layer · <part>" when a module
has several per-layer sections (TabICLv2: "Compression layer · columns", "Compression layer · rows"). Output names may contain "{layer}", expanded for every layer of the section when it is per
layer (each per-layer section counts its own layers).

`formula` is LaTeX as KaTeX renders it (inline math, no $ delimiters; words in \\text{}): a short
operation like `Q = x W_Q`, never weight values. web/src/lib/formulas.test.ts renders every published
formula.

Shape kinds (row_vectors, ...) say what a tensor looks like and take one optional `from` input.
Operation kinds say how it was computed, and every one of their slots must be filled, e.g. an
`add_norm` stage's `x` is its residual (skip connection). `residual_add` keeps the shape of its
`x` (row, cell or token vectors), so its axes are those of x's kind. Breakdown stages are leaves:
no inputs.
"""

ROW_VECTORS = ("rows", "batch", "dim")
HEAD_VECTORS = ("batch", "heads", "rows", "dim")
ATTENTION = ("batch", "heads", "rows", "rows")
SAME_AS_X = None  # axes of the stage its `x` input names

# kind -> (axes of the ONNX output, input slots). The rank is checked against the graph.
KINDS = {
    # shape kinds
    "row_vectors": (ROW_VECTORS, ("from",)),  # one vector per row
    "feature_mask": (("batch", "features"), ("from",)),  # bool per feature
    "head_vectors": (HEAD_VECTORS, ("from",)),  # one vector per head and row
    "head_scalars": (("batch", "heads"), ("from",)),  # one number per head (e.g. a query scale)
    "class_probs": (("rows", "batch", "classes"), ("from",)),  # probabilities per row
    "target_values": (("rows", "batch"), ("from",)),  # one number per row (regression target or prediction)
    "quantiles": (("rows", "batch", "quantiles"), ("from",)),  # a predicted distribution per row, ascending
    "head_channels": (("batch", "heads", "dim"), ("from",)),  # one vector per head (e.g. a per-channel scale)
    "cell_vectors": (("rows", "batch", "cells", "dim"), ("from",)),  # one vector per row and cell
    "cell_head_vectors": (("batch", "cells", "heads", "rows", "dim"), ("from",)),  # per cell, head and row
    "token_vectors": (("rows", "batch", "tokens", "dim"), ("from",)),  # a row's tokens (readouts + cells)
    "token_head_vectors": (("rows", "batch", "heads", "tokens", "dim"), ("from",)),
    "token_attention": (("rows", "batch", "heads", "tokens", "tokens"), ("from",)),  # within a row
    "point_vectors": (("batch", "cells", "points", "dim"), ("from",)),  # learned (inducing) points per cell
    "point_head_vectors": (("batch", "cells", "heads", "points", "dim"), ("from",)),
    "point_row_attention": (("batch", "cells", "heads", "points", "rows"), ("from",)),  # points attend to rows
    "row_point_attention": (("batch", "cells", "heads", "rows", "points"), ("from",)),  # rows attend to points
    # rows x train rows per cell through the inducing points: mean over heads of from_points (rows <-
    # points) times mean over heads of to_points (points <- rows), an attention rollout
    "induced_attention": (("batch", "cells", "rows", "rows"), ("to_points", "from_points")),
    # operation kinds
    "query": (HEAD_VECTORS, ("from",)),
    "key": (HEAD_VECTORS, ("from",)),
    "value": (HEAD_VECTORS, ("from",)),
    "attention_scores": (ATTENTION, ("query", "key")),  # queries x keys, before the softmax
    "attention_probs": (ATTENTION, ("scores",)),  # queries x keys, rows sum to 1
    "attention_context": (HEAD_VECTORS, ("probs", "value")),  # probs · value
    "add_norm": (ROW_VECTORS, ("x", "sublayer")),  # norm(x + sublayer); x is the residual
    "residual_add": (SAME_AS_X, ("x", "sublayer")),  # x + sublayer (pre-norm blocks); x is the residual
}
SHAPE_KINDS = {k for k, (_, slots) in KINDS.items() if slots == ("from",)} - {"query", "key", "value"}

# What a section of the forward pass does
SECTION_ROLES = {"preprocessing", "embedding", "layer", "prediction"}

# The modules sections are grouped into, in forward-pass order: id -> name (the frontend's titles
# are "<name> Module"; per-layer sections are titled "<name> layer")
MODULES = {"input": "Input", "compression": "Compression", "icl": "ICL", "output": "Output"}
OPTIONAL_MODULES = {"compression"}

# What the model predicts; decides the readout keys of `final` and `logit_lens` (output names)
TASKS = {"classification", "regression"}
FINAL_KEYS = {
    "classification": ("probs", "pred", "accuracy"),  # class_probs, (rows, batch) int64, (batch,)
    # pred = mean of the quantiles, median, lower / upper = the 10% / 90% quantiles (rows, batch);
    # quantiles (rows, batch, Q) ascending; r2 / rmse (batch,) over the test rows with a known target
    "regression": ("pred", "median", "lower", "upper", "quantiles", "r2", "rmse"),
}
LENS_KEYS = {
    "classification": ("probs", "accuracy"),
    "regression": ("pred", "lower", "upper", "quantiles", "r2", "rmse"),
}

# Where a logit lens' per-layer readouts come from
LENS_SOURCES = {
    "trained",  # a probe trained per layer
    "final_head",  # the model's own final norm + head applied to every layer (untrained)
}

# What a graph input means, i.e. how the frontend fills it
INPUT_BINDINGS = {
    "features",  # (rows, batch, features) table cells, NaN for empty
    "labels",  # (rows, batch) class index per row, -1 for unknown
    "targets",  # (rows, batch) regression target per row, NaN for unknown
    "train_size",  # int64 scalar, the number of train rows
    "num_classes",  # int64 scalar, the dataset's class count
    "default_layer_weights",  # the manifest's default_layer_weights
}


# Where a section's explanation comes from
REFERENCE_SOURCES = {"paper", "blog", "code"}

SECTION_INPUT = "input"

# The feature cap of every model (limits.max_features at most this): a run's outputs live in the browser,
# and per-cell models grow with the features (Kumo Tabular and TabICLv2 ~130 MB per run at 100 rows × 12).
MAX_FEATURES = 12


def stage(id: str, title: str, output: str, kind: str, formula: str = "", *, inputs: dict[str, str] | None = None,
          part: str | None = None, breakdown: list[dict] | None = None) -> dict:
    s = {"id": id, "title": title, "output": output, "kind": kind, "formula": formula}
    if inputs is not None:
        s["inputs"] = inputs
    if part is not None:
        s["part"] = part
    if breakdown is not None:
        s["breakdown"] = breakdown
    return s


def add_norm_breakdown(x: tuple[str, str], sublayer: tuple[str, str], prefix: str, output: str) -> list[dict]:
    """Sub-steps of a post-norm residual block, out = LayerNorm(x + w · sublayer): x and sublayer
    are (output, title); prefix names the <prefix>_{residual, norm_mean, norm_std, normalized}
    outputs; output is the normed result."""
    return [
        stage("x", x[1], x[0], "row_vectors", r"x"),
        stage("sublayer", sublayer[1], sublayer[0], "row_vectors", r"f(x)"),
        stage("residual", "Residual sum", f"{prefix}_residual", "row_vectors", r"s = x + w \cdot f(x)"),
        stage("mean", "Mean", f"{prefix}_norm_mean", "row_vectors", r"\mu = \operatorname{mean}(s)"),
        stage("std", "Std", f"{prefix}_norm_std", "row_vectors", r"\sigma = \sqrt{\operatorname{var}(s) + \varepsilon}"),
        stage("normalized", "Normalized", f"{prefix}_normalized", "row_vectors", r"n = \frac{s - \mu}{\sigma}"),
        stage("output", "Scale & shift", output, "row_vectors", r"\gamma \odot n + \beta"),
    ]


def attention_stages(prefix: str, *, q: str = r"Q = x W_Q", k: str = r"K = x W_K", v: str = r"V = x W_V",
                     scores: str = r"S = \frac{Q K^\top}{\sqrt{d}}",
                     probs: str = r"P = \operatorname{softmax}_{\text{train keys}}(S)",
                     out: str = r"\operatorname{concat}(\text{heads})\, W_O", part: str = "Attention",
                     x: str = SECTION_INPUT,
                     breakdowns: dict[str, list[dict]] | None = None) -> list[dict]:
    """The stages of a multi-head attention over rows, in order: query, key, value (from `x`), scores,
    probabilities, context, attention output. Outputs are <prefix>_{q, k, v, scores, probs, context, out};
    the formulas are the arguments; `breakdowns` adds steps to q / k / v (by stage id)."""
    breakdowns = breakdowns or {}
    qkv = [stage(id, title, f"{prefix}_{id}", id_kind, formula, inputs={"from": x}, part=part,
                 breakdown=breakdowns.get(id))
           for id, title, id_kind, formula in (("q", "Query", "query", q), ("k", "Key", "key", k),
                                               ("v", "Value", "value", v))]
    return qkv + [
        stage("scores", "Scores", f"{prefix}_scores", "attention_scores", scores,
              inputs={"query": "q", "key": "k"}, part=part),
        stage("probs", "Attention", f"{prefix}_probs", "attention_probs", probs, inputs={"scores": "scores"},
              part=part),
        stage("context", "Context", f"{prefix}_context", "attention_context", r"P V",
              inputs={"probs": "probs", "value": "v"}, part=part),
        stage("attn_out", "Attention output", f"{prefix}_out", "row_vectors", out, inputs={"from": "context"},
              part=part),
    ]


def expand(name: str, layers: int) -> list[str]:
    return [name.format(layer=l) for l in range(layers)] if "{layer}" in name else [name]


def section_layers(section: dict) -> int:
    """How many layers a section's "{layer}" names expand to (0 = not per layer)."""
    return section.get("layers", {}).get("count", 0) if section.get("per_layer") else 0


def validate_structure(structure: dict, input_names: list[str], output_ranks: dict[str, int]) -> list[str]:
    """Errors in a structure spec against the graph's inputs and its outputs' ranks."""
    errors = []
    if set(structure["inputs"]) != set(input_names):
        errors.append(f"structure inputs {sorted(structure['inputs'])} != graph inputs {sorted(input_names)}")
    errors += [f"unknown input binding {b!r}" for b in structure["inputs"].values() if b not in INPUT_BINDINGS]
    if structure.get("limits", {}).get("max_features", 0) > MAX_FEATURES:
        errors.append(f"limits.max_features {structure['limits']['max_features']} > MAX_FEATURES {MAX_FEATURES} "
                      "(the global feature cap)")
    if "layers" in structure:
        errors.append("top-level 'layers' is gone: per-layer sections carry 'layers', probes are 'logit_lens'")

    sections = {s["id"]: s for s in structure["sections"]}
    task = structure.get("task", "classification")
    if task not in TASKS:
        errors.append(f"unknown task {task!r}")
        task = "classification"
    missing = [key for key in FINAL_KEYS[task] if key not in structure["final"]]
    errors += [f"final: no {key!r} ({task})" for key in missing]
    referenced = [(structure["final"][key], None) for key in FINAL_KEYS[task] if key not in missing]
    if lens := structure.get("logit_lens"):
        if lens.get("source") not in LENS_SOURCES:
            errors.append(f"logit_lens: unknown source {lens.get('source')!r}")
        lens_section = sections.get(lens.get("section"))
        if lens_section is None or not lens_section.get("per_layer"):
            errors.append(f"logit_lens: section {lens.get('section')!r} is not a per-layer section")
        else:
            errors += [f"logit_lens: no {key!r} ({task})" for key in LENS_KEYS[task] if key not in lens]
            referenced += [(n, None) for key in LENS_KEYS[task] if key in lens
                           for n in expand(lens[key], section_layers(lens_section))]
    if cells := structure.get("cells"):
        if cells.get("section") not in sections:
            errors.append(f"cells: unknown section {cells.get('section')!r}")
        referenced += [(cells["features"], None), (cells["count"], None)]
        for name, rank in ((cells["features"], 3), (cells["count"], 1)):
            if output_ranks.get(name, rank) != rank:
                errors.append(f"cells: output {name!r} must have rank {rank}")

    errors += validate_modules(structure)
    for section in structure["sections"]:
        if section.get("role") not in SECTION_ROLES:
            errors.append(f"section {section['id']}: unknown role {section.get('role')!r}")
        if not isinstance(section.get("per_layer"), bool):
            errors.append(f"section {section['id']}: per_layer must be a bool")
        elif section["per_layer"] and not (isinstance(section.get("layers"), dict)
                                           and section["layers"].get("count", 0) > 0):
            errors.append(f"section {section['id']}: a per-layer section needs layers.count > 0")
        layers = section_layers(section)
        kinds = {}  # stage id -> kind, to resolve SAME_AS_X
        seen = {SECTION_INPUT}
        for s in section["stages"]:
            where = f"stage {section['id']}.{s['id']}"
            for sub in [s, *s.get("breakdown", [])]:
                if sub is not s and ("breakdown" in sub or "inputs" in sub):
                    errors.append(f"{where}: breakdown stage {sub['id']!r} has a breakdown or inputs")
                if sub["kind"] not in KINDS:
                    errors.append(f"{where}: unknown kind {sub['kind']!r}")
                    continue
                kind = sub["kind"]
                if KINDS[kind][0] is SAME_AS_X:
                    kind = kinds.get(s.get("inputs", {}).get("x")) if sub is s else None
                referenced += [(n, kind) for n in expand(sub["output"], layers)]
            if s["kind"] in KINDS:
                inputs, slots = s.get("inputs", {}), KINDS[s["kind"]][1]
                errors += [f"{where}: kind {s['kind']!r} has no input slot {k!r}" for k in inputs if k not in slots]
                if s["kind"] not in SHAPE_KINDS:
                    errors += [f"{where}: input slot {k!r} is empty" for k in slots if k not in inputs]
                errors += [f"{where}: input {k} = {v!r} is not an earlier stage" for k, v in inputs.items()
                           if v not in seen]
                own = s["kind"] if KINDS[s["kind"]][0] is not SAME_AS_X else kinds.get(inputs.get("x"))
                kinds[s["id"]] = own
            seen.add(s["id"])
    for name, kind in referenced:
        if name not in output_ranks:
            errors.append(f"output {name!r} is not a graph output")
        elif kind is not None and output_ranks[name] != len(KINDS[kind][0]):
            errors.append(f"output {name!r} has rank {output_ranks[name]}, kind {kind!r} needs "
                          f"{len(KINDS[kind][0])} {KINDS[kind][0]}")
    return errors


def validate_modules(structure: dict) -> list[str]:
    """Every section names a module; modules come in MODULES order, each in consecutive sections, all
    but the optional ones present, each described; per-layer sections are titled "<name> layer" or
    "<name> layer · <part>"."""
    errors = []
    order = list(MODULES)
    used = []
    for section in structure["sections"]:
        module = section.get("module")
        if module not in MODULES:
            errors.append(f"section {section['id']}: unknown module {module!r}")
            continue
        if used and order.index(module) < order.index(used[-1]):
            errors.append(f"section {section['id']}: module {module!r} comes after {used[-1]!r}")  # or is split
        if not used or used[-1] != module:
            used.append(module)
        title, expected = section.get("title") or "", f"{MODULES[module]} layer"
        if section.get("per_layer") and title != expected and not title.startswith(f"{expected} · "):
            errors.append(f"section {section['id']}: a per-layer section of module {module!r} is titled "
                          f"{MODULES[module] + ' layer'!r}, not {section.get('title')!r}")
    errors += [f"modules: no section in module {m!r}" for m in MODULES if m not in OPTIONAL_MODULES and m not in used]
    described = structure.get("modules", {})
    errors += [f"modules: {m!r} has no description" for m in dict.fromkeys(used)
               if not (described.get(m) or {}).get("description")]
    errors += [f"modules: {m!r} is described but no section uses it" for m in described if m not in used]
    return errors


def validate_explanations(structure: dict) -> list[str]:
    """The texts of the guided tour (tfm_viz/explanations.py): a model summary, and per section an explanation
    with at least one reference {source, label, url}. Checked by export_onnx.py and the tests, apart from
    validate_structure, which only checks the graph."""
    errors = [] if isinstance(structure.get("summary"), str) and structure["summary"].strip() else ["no summary"]
    for section in structure["sections"]:
        where = f"section {section['id']}"
        if not (isinstance(section.get("explanation"), str) and section["explanation"].strip()):
            errors.append(f"{where}: no explanation")
        references = section.get("references")
        if not (isinstance(references, list) and references):
            errors.append(f"{where}: no references")
            continue
        for r in references:
            if not isinstance(r, dict) or set(r) != {"source", "label", "url"}:
                errors.append(f"{where}: a reference is {{source, label, url}}, not {r!r}")
            elif r["source"] not in REFERENCE_SOURCES:
                errors.append(f"{where}: unknown reference source {r['source']!r}")
            elif not (r["label"].strip() and r["url"].startswith("https://")):
                errors.append(f"{where}: reference {r['label']!r} needs a label and an https url")
    return errors
