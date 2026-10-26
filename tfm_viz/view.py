"""The view spec: how the web frontend shows a model's ONNX outputs. Each exporter writes one
into manifest.json under "view"; the frontend has one generic renderer per entry in RENDERERS
(web/src/lib/renderers/<name>.svelte) and no model-specific code.

    {
      "inputs":   {graph input: binding}  # what the UI feeds; bindings in INPUT_BINDINGS
      "limits":   {"max_features": int, "max_classes": int}
      "layers":   {"count", "heads", "accuracy", "probs"}  # pager, mini-map, evolution strip
      "final":    {"probs", "pred", "accuracy"}
      "sections": [{"id", "title", "per_layer": bool, "stages": [stage, ...]}, ...]
    }
    stage = {"id", "title", "output", "renderer", "formula",  # plus, optionally:
             "part": str,                 # sub-heading; consecutive stages with the same part are grouped
             "residual": {"from": id},    # skip connection into this stage from an earlier stage of the
                                          # section, or from "input" (the section's input)
             "breakdown": [stage, ...]}   # sub-steps shown left to right when the stage is opened

Sections are the flow's header groups, in forward-pass order. Output names may contain
"{layer}", expanded for every layer when the section is per layer.
"""

# renderer -> rank of the ONNX output it shows
RENDERERS = {
    "RowMatrix": 3,  # (rows, batch, dim): one strip per row
    "FeatureMask": 2,  # (batch, features) bool
    "HeadMatrix": 4,  # (batch, heads, rows, dim): one matrix per head
    "AttentionMatrix": 4,  # (batch, heads, rows, rows): queries x keys per head
    "ClassProbs": 3,  # (rows, batch, classes) probabilities
}

# How the frontend fills a graph input
INPUT_BINDINGS = {
    "features",  # (rows, batch, features) table cells, NaN for empty
    "labels",  # (rows, batch) class index per row, -1 for unknown
    "train_size",  # int64 scalar from the split slider
    "num_classes",  # int64 scalar, the dataset's class count
    "default_layer_weights",  # the manifest's default_layer_weights
}


SECTION_INPUT = "input"


def stage(id: str, title: str, output: str, renderer: str, formula: str = "", *, part: str | None = None,
          residual_from: str | None = None, breakdown: list[dict] | None = None) -> dict:
    s = {"id": id, "title": title, "output": output, "renderer": renderer, "formula": formula}
    if part is not None:
        s["part"] = part
    if residual_from is not None:
        s["residual"] = {"from": residual_from}
    if breakdown is not None:
        s["breakdown"] = breakdown
    return s


def add_norm_breakdown(x: tuple[str, str], sublayer: tuple[str, str], prefix: str, output: str) -> list[dict]:
    """Sub-steps of a post-norm residual block, out = LayerNorm(x + w · sublayer): x and sublayer
    are (output, title); prefix names the <prefix>_{residual, norm_mean, norm_std, normalized}
    outputs; output is the normed result."""
    return [
        stage("x", x[1], x[0], "RowMatrix", "x"),
        stage("sublayer", sublayer[1], sublayer[0], "RowMatrix", "f(x)"),
        stage("residual", "Residual sum", f"{prefix}_residual", "RowMatrix", "s = x + w · f(x)"),
        stage("mean", "Mean", f"{prefix}_norm_mean", "RowMatrix", "μ = mean(s)"),
        stage("std", "Std", f"{prefix}_norm_std", "RowMatrix", "σ = √(var(s) + ε)"),
        stage("normalized", "Normalized", f"{prefix}_normalized", "RowMatrix", "n = (s − μ) / σ"),
        stage("output", "Scale & shift", output, "RowMatrix", "γ ⊙ n + β"),
    ]


def expand(name: str, layers: int) -> list[str]:
    return [name.format(layer=l) for l in range(layers)] if "{layer}" in name else [name]


def validate_view(view: dict, input_names: list[str], output_ranks: dict[str, int]) -> list[str]:
    """Errors in a view spec against the graph's inputs and its outputs' ranks."""
    errors = []
    if set(view["inputs"]) != set(input_names):
        errors.append(f"view inputs {sorted(view['inputs'])} != graph inputs {sorted(input_names)}")
    errors += [f"unknown input binding {b!r}" for b in view["inputs"].values() if b not in INPUT_BINDINGS]

    layers = view["layers"]["count"]
    referenced = [(n, None) for key in ("accuracy", "probs") for n in expand(view["layers"][key], layers)]
    referenced += [(view["final"][key], None) for key in ("probs", "pred", "accuracy")]
    for section in view["sections"]:
        seen = {SECTION_INPUT}
        for s in section["stages"]:
            where = f"stage {section['id']}.{s['id']}"
            for sub in [s, *s.get("breakdown", [])]:
                if "breakdown" in sub and sub is not s:
                    errors.append(f"{where}: breakdown stage {sub['id']!r} has its own breakdown")
                if sub["renderer"] not in RENDERERS:
                    errors.append(f"{where}: unknown renderer {sub['renderer']!r}")
                    continue
                names = expand(sub["output"], layers if section.get("per_layer") else 0) or [sub["output"]]
                referenced += [(n, RENDERERS[sub["renderer"]]) for n in names]
            if "residual" in s and s["residual"]["from"] not in seen:
                errors.append(f"{where}: residual from {s['residual']['from']!r} is not an earlier stage")
            seen.add(s["id"])
    for name, rank in referenced:
        if name not in output_ranks:
            errors.append(f"output {name!r} is not a graph output")
        elif rank is not None and output_ranks[name] != rank:
            errors.append(f"output {name!r} has rank {output_ranks[name]}, its renderer needs {rank}")
    return errors
