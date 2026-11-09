"""Contract between the exporters and the web frontend: every model's structure spec only names
graph inputs and outputs that exist, with the rank its kind has, and the frontend knows the same
kinds, input slots, section roles and input bindings (web/src/lib/types.ts; the TypeScript compiler then
checks that every kind has a renderer and every role a presentation)."""
import re

import pytest
import torch

from tfm_viz import ROOT
from tfm_viz.exporters import REGISTRY
from tfm_viz.structure import INPUT_BINDINGS, KINDS, LENS_SOURCES, SECTION_ROLES, stage, validate_structure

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
                                          ("SectionRole", SECTION_ROLES), ("InputBinding", INPUT_BINDINGS),
                                          ("LensSource", LENS_SOURCES)])
def test_frontend_knows_vocabulary(name, values):
    assert ts_union(name) == set(values)


def test_validate_structure_rejects_bad_stages():
    s = stage("b", "B", "out", "add_norm", inputs={"x": "later", "skip": "input"},
              breakdown=[stage("x", "X", "missing", "row_vectors"), stage("y", "Y", "out", "head_vectors")])
    structure = {"inputs": {}, "final": {"probs": "out", "pred": "acc", "accuracy": "acc"},
                 "logit_lens": {"section": "s", "source": "guessed", "accuracy": "acc", "probs": "out"},
                 "sections": [{"id": "s", "title": "S", "role": "decoration", "per_layer": False,
                               "stages": [s, stage("later", "L", "out", "row_vectors")]},
                              {"id": "l", "title": "L", "role": "layer", "per_layer": True, "stages": []}]}
    errors = validate_structure(structure, [], {"out": 3, "acc": 1})
    assert any("unknown source 'guessed'" in e for e in errors)
    assert any("section 's' is not a per-layer section" in e for e in errors)
    assert any("section l: a per-layer section needs layers.count > 0" in e for e in errors)
    assert any("unknown role 'decoration'" in e for e in errors)
    assert any("input x = 'later' is not an earlier stage" in e for e in errors)
    assert any("no input slot 'skip'" in e for e in errors)
    assert any("input slot 'sublayer' is empty" in e for e in errors)
    assert any("'missing' is not a graph output" in e for e in errors)
    assert any("'out' has rank 3, kind 'head_vectors' needs 4" in e for e in errors)


def test_residual_add_takes_the_shape_of_x():
    stages = [stage("cells", "Cells", "cells", "cell_vectors"),
              stage("sum", "Sum", "sum", "residual_add", inputs={"x": "cells", "sublayer": "cells"})]
    structure = {"inputs": {}, "final": {"probs": "p", "pred": "p", "accuracy": "p"},
                 "sections": [{"id": "s", "title": "S", "role": "layer", "per_layer": False, "stages": stages}]}
    assert validate_structure(structure, [], {"cells": 4, "sum": 4, "p": 1}) == []
    errors = validate_structure(structure, [], {"cells": 4, "sum": 3, "p": 1})
    assert any("'sum' has rank 3, kind 'cell_vectors' needs 4" in e for e in errors)
