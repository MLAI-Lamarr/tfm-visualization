"""The structure spec: what a model's ONNX graph computes, in forward-pass order. Each exporter
writes one into manifest.json under "structure". It describes the graph, not the page: every
stage names its output's `kind` (what the tensor is), and the web frontend decides how each kind
and each section role is shown (web/src/lib/renderers/index.ts, web/src/lib/view.ts).

    {
      "inputs":   {graph input: binding}  # what each input means; bindings in INPUT_BINDINGS
      "limits":   {"max_features": int, "max_classes": int}
      "layers":   {"count", "heads", "accuracy", "probs"}  # per-layer probe readouts
      "final":    {"probs", "pred", "accuracy"}
      "sections": [{"id", "title", "role", "per_layer": bool, "stages": [stage, ...]}, ...]
    }
    stage = {"id", "title", "output", "kind", "formula",  # plus, optionally:
             "inputs": {slot: id},        # what the stage is computed from: an earlier stage of the
                                          # section, or "input" (the section's input); the slots
                                          # are fixed per kind (KINDS)
             "part": str,                 # sub-block of the forward pass (e.g. Attention, MLP);
                                          # consecutive stages with the same part belong together
             "breakdown": [stage, ...]}   # the steps that compute this stage, in order

Sections are the forward pass's blocks, in order; `role` (SECTION_ROLES) says what the block
does. Output names may contain "{layer}", expanded for every layer when the section is per layer.

Shape kinds (row_vectors, ...) say what a tensor looks like and take one optional `from` input.
Operation kinds say how it was computed, and every one of their slots must be filled, e.g. an
`add_norm` stage's `x` is its residual (skip connection). Breakdown stages are leaves: no inputs.
"""

ROW_VECTORS = ("rows", "batch", "dim")
HEAD_VECTORS = ("batch", "heads", "rows", "dim")
ATTENTION = ("batch", "heads", "rows", "rows")

# kind -> (axes of the ONNX output, input slots). The rank is checked against the graph.
KINDS = {
    # shape kinds
    "row_vectors": (ROW_VECTORS, ("from",)),  # one vector per row
    "feature_mask": (("batch", "features"), ("from",)),  # bool per feature
    "head_vectors": (HEAD_VECTORS, ("from",)),  # one vector per head and row
    "class_probs": (("rows", "batch", "classes"), ("from",)),  # probabilities per row
    # operation kinds
    "query": (HEAD_VECTORS, ("from",)),
    "key": (HEAD_VECTORS, ("from",)),
    "value": (HEAD_VECTORS, ("from",)),
    "attention_scores": (ATTENTION, ("query", "key")),  # queries x keys, before the softmax
    "attention_probs": (ATTENTION, ("scores",)),  # queries x keys, rows sum to 1
    "attention_context": (HEAD_VECTORS, ("probs", "value")),  # probs · value
    "add_norm": (ROW_VECTORS, ("x", "sublayer")),  # norm(x + sublayer); x is the residual
}
SHAPE_KINDS = {"row_vectors", "feature_mask", "head_vectors", "class_probs"}

# What a section of the forward pass does
SECTION_ROLES = {"preprocessing", "embedding", "layer", "prediction"}

# What a graph input means, i.e. how the frontend fills it
INPUT_BINDINGS = {
    "features",  # (rows, batch, features) table cells, NaN for empty
    "labels",  # (rows, batch) class index per row, -1 for unknown
    "train_size",  # int64 scalar, the number of train rows
    "num_classes",  # int64 scalar, the dataset's class count
    "default_layer_weights",  # the manifest's default_layer_weights
}


SECTION_INPUT = "input"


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
        stage("x", x[1], x[0], "row_vectors", "x"),
        stage("sublayer", sublayer[1], sublayer[0], "row_vectors", "f(x)"),
        stage("residual", "Residual sum", f"{prefix}_residual", "row_vectors", "s = x + w · f(x)"),
        stage("mean", "Mean", f"{prefix}_norm_mean", "row_vectors", "μ = mean(s)"),
        stage("std", "Std", f"{prefix}_norm_std", "row_vectors", "σ = √(var(s) + ε)"),
        stage("normalized", "Normalized", f"{prefix}_normalized", "row_vectors", "n = (s − μ) / σ"),
        stage("output", "Scale & shift", output, "row_vectors", "γ ⊙ n + β"),
    ]


def expand(name: str, layers: int) -> list[str]:
    return [name.format(layer=l) for l in range(layers)] if "{layer}" in name else [name]


def validate_structure(structure: dict, input_names: list[str], output_ranks: dict[str, int]) -> list[str]:
    """Errors in a structure spec against the graph's inputs and its outputs' ranks."""
    errors = []
    if set(structure["inputs"]) != set(input_names):
        errors.append(f"structure inputs {sorted(structure['inputs'])} != graph inputs {sorted(input_names)}")
    errors += [f"unknown input binding {b!r}" for b in structure["inputs"].values() if b not in INPUT_BINDINGS]

    layers = structure["layers"]["count"]
    referenced = [(n, None) for key in ("accuracy", "probs") for n in expand(structure["layers"][key], layers)]
    referenced += [(structure["final"][key], None) for key in ("probs", "pred", "accuracy")]
    for section in structure["sections"]:
        if section.get("role") not in SECTION_ROLES:
            errors.append(f"section {section['id']}: unknown role {section.get('role')!r}")
        if not isinstance(section.get("per_layer"), bool):
            errors.append(f"section {section['id']}: per_layer must be a bool")
        seen = {SECTION_INPUT}
        for s in section["stages"]:
            where = f"stage {section['id']}.{s['id']}"
            for sub in [s, *s.get("breakdown", [])]:
                if sub is not s and ("breakdown" in sub or "inputs" in sub):
                    errors.append(f"{where}: breakdown stage {sub['id']!r} has a breakdown or inputs")
                if sub["kind"] not in KINDS:
                    errors.append(f"{where}: unknown kind {sub['kind']!r}")
                    continue
                names = expand(sub["output"], layers if section.get("per_layer") else 0) or [sub["output"]]
                referenced += [(n, sub["kind"]) for n in names]
            if s["kind"] in KINDS:
                inputs, slots = s.get("inputs", {}), KINDS[s["kind"]][1]
                errors += [f"{where}: kind {s['kind']!r} has no input slot {k!r}" for k in inputs if k not in slots]
                if s["kind"] not in SHAPE_KINDS:
                    errors += [f"{where}: input slot {k!r} is empty" for k in slots if k not in inputs]
                errors += [f"{where}: input {k} = {v!r} is not an earlier stage" for k, v in inputs.items()
                           if v not in seen]
            seen.add(s["id"])
    for name, kind in referenced:
        if name not in output_ranks:
            errors.append(f"output {name!r} is not a graph output")
        elif kind is not None and output_ranks[name] != len(KINDS[kind][0]):
            errors.append(f"output {name!r} has rank {output_ranks[name]}, kind {kind!r} needs "
                          f"{len(KINDS[kind][0])} {KINDS[kind][0]}")
    return errors
