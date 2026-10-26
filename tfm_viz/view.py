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
    stage = {"id", "title", "output", "renderer", "formula"}

Output names may contain "{layer}", expanded for every layer when the section is per layer.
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


def stage(id: str, title: str, output: str, renderer: str, formula: str = "") -> dict:
    return {"id": id, "title": title, "output": output, "renderer": renderer, "formula": formula}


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
        for s in section["stages"]:
            if s["renderer"] not in RENDERERS:
                errors.append(f"stage {section['id']}.{s['id']}: unknown renderer {s['renderer']!r}")
                continue
            names = expand(s["output"], layers if section.get("per_layer") else 0) or [s["output"]]
            referenced += [(n, RENDERERS[s["renderer"]]) for n in names]
    for name, rank in referenced:
        if name not in output_ranks:
            errors.append(f"output {name!r} is not a graph output")
        elif rank is not None and output_ranks[name] != rank:
            errors.append(f"output {name!r} has rank {output_ranks[name]}, its renderer needs {rank}")
    return errors
