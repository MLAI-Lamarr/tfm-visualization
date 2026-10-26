"""Contract between the exporters and the web frontend: every model's structure spec only names
graph inputs and outputs that exist, with the rank its kind has, and the frontend knows the same
kinds, input slots, section roles and input bindings (web/src/lib/types.ts; the TypeScript compiler then
checks that every kind has a renderer and every role a presentation)."""
import re

import pytest
import torch

from tfm_viz import ROOT
from tfm_viz.data import PRESETS, preset
from tfm_viz.exporters import REGISTRY
from tfm_viz.structure import INPUT_BINDINGS, KINDS, SECTION_ROLES, stage, validate_structure

TYPES_TS = ROOT / "web" / "src" / "lib" / "types.ts"


def ts_union(name: str) -> set[str]:
    """The string literals of `export type <name> = 'a' | 'b' ...;` in web/src/lib/types.ts."""
    match = re.search(rf"export type {name} =([^;]*);", TYPES_TS.read_text())
    assert match, f"no type {name} in {TYPES_TS}"
    return set(re.findall(r"'([^']*)'", match.group(1)))


@pytest.mark.parametrize("model", sorted(REGISTRY))
def test_structure_matches_graph(model):
    spec = REGISTRY[model].build()
    assert "structure" in spec.metadata, f"{model} exporter writes no structure spec"
    with torch.no_grad():
        outputs = spec.module(*spec.sample_inputs.values())
    ranks = {name: t.ndim for name, t in zip(spec.output_names, outputs)}
    assert validate_structure(spec.metadata["structure"], spec.input_names, ranks) == []


@pytest.mark.parametrize("name, values", [("Kind", KINDS), ("Slot", {s for _, slots in KINDS.values() for s in slots}),
                                          ("SectionRole", SECTION_ROLES), ("InputBinding", INPUT_BINDINGS)])
def test_frontend_knows_vocabulary(name, values):
    assert ts_union(name) == set(values)


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset(name):
    p = preset(name)
    assert len(p["samples"]) > 1
    assert len({tuple(map(tuple, s["rows"])) for s in p["samples"]}) == len(p["samples"]), "samples repeat"
    for s in p["samples"]:
        assert len(s["rows"]) == len(s["labels"]) and 0 < p["train_size"] < len(s["rows"])
        assert all(len(r) == len(p["feature_names"]) for r in s["rows"])
        assert set(s["labels"]) <= set(range(len(p["class_names"])))


def test_validate_structure_rejects_bad_stages():
    s = stage("b", "B", "out", "add_norm", inputs={"x": "later", "skip": "input"},
              breakdown=[stage("x", "X", "missing", "row_vectors"), stage("y", "Y", "out", "head_vectors")])
    structure = {"inputs": {}, "layers": {"count": 1, "heads": 1, "accuracy": "acc", "probs": "out"},
                 "final": {"probs": "out", "pred": "acc", "accuracy": "acc"},
                 "sections": [{"id": "s", "title": "S", "role": "decoration", "per_layer": False,
                               "stages": [s, stage("later", "L", "out", "row_vectors")]}]}
    errors = validate_structure(structure, [], {"out": 3, "acc": 1})
    assert any("unknown role 'decoration'" in e for e in errors)
    assert any("input x = 'later' is not an earlier stage" in e for e in errors)
    assert any("no input slot 'skip'" in e for e in errors)
    assert any("input slot 'sublayer' is empty" in e for e in errors)
    assert any("'missing' is not a graph output" in e for e in errors)
    assert any("'out' has rank 3, kind 'head_vectors' needs 4" in e for e in errors)
