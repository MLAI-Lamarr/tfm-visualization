"""Contract between the exporters and the web frontend: every model's structure spec only names
graph inputs and outputs that exist, with the rank its kind has, and the frontend knows the same
kinds, input slots, section roles, modules and input bindings (web/src/lib/types.ts; the TypeScript compiler then
checks that every kind has a renderer and every role a presentation)."""
import re

import pytest
import torch

from tfm_viz import ROOT
from tfm_viz.exporters import REGISTRY
from tfm_viz.structure import (INPUT_BINDINGS, KINDS, LENS_SOURCES, MAX_FEATURES, MODULES, REFERENCE_SOURCES,
                               SECTION_ROLES, TASKS, stage, validate_explanations, validate_structure)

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
    # the guided tour has a step per section: every one is explained, with references
    assert validate_explanations(spec.metadata["structure"]) == []


@pytest.mark.parametrize("name, values", [("Kind", KINDS), ("Slot", {s for _, slots in KINDS.values() for s in slots}),
                                          ("SectionRole", SECTION_ROLES), ("InputBinding", INPUT_BINDINGS),
                                          ("LensSource", LENS_SOURCES), ("Module", MODULES), ("Task", TASKS),
                                          ("ReferenceSource", REFERENCE_SOURCES)])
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
                 "modules": {m: {"description": m} for m in ("input", "icl", "output")},
                 "sections": [{"id": m, "title": m, "role": "layer", "module": m, "per_layer": False,
                               "stages": stages if m == "icl" else []} for m in ("input", "icl", "output")]}
    assert validate_structure(structure, [], {"cells": 4, "sum": 4, "p": 1}) == []
    errors = validate_structure(structure, [], {"cells": 4, "sum": 3, "p": 1})
    assert any("'sum' has rank 3, kind 'cell_vectors' needs 4" in e for e in errors)


def test_validate_structure_checks_modules():
    def section(id, module, title="S", per_layer=False):
        return {"id": id, "title": title, "role": "layer", "module": module, "per_layer": per_layer,
                "layers": {"count": 1, "heads": 1}, "stages": []}

    def errors(sections, modules=("input", "icl", "output")):
        structure = {"inputs": {}, "final": {"probs": "p", "pred": "p", "accuracy": "p"},
                     "modules": {m: {"description": m} for m in modules}, "sections": sections}
        return validate_structure(structure, [], {"p": 1})

    good = [section("a", "input"), section("b", "input"), section("c", "compression", "Compression layer", True),
            section("d", "icl", "ICL layer", True), section("e", "output")]
    assert errors(good, MODULES) == []
    assert errors([s for s in good if s["module"] != "compression"]) == []  # compression is optional
    assert any("module 'input' comes after 'icl'" in e
               for e in errors([section("a", "input"), section("d", "icl"), section("b", "input"), section("e", "output")]))
    assert any("no section in module 'output'" in e for e in errors(good[:4], MODULES))
    assert any("unknown module 'decoder'" in e for e in errors([*good, section("f", "decoder")], MODULES))
    assert any("'compression' has no description" in e for e in errors(good))
    assert any("'compression' is described but no section uses it" in e
               for e in errors([s for s in good if s["module"] != "compression"], MODULES))
    assert any("is titled 'ICL layer', not 'Layer'" in e
               for e in errors([good[0], section("d", "icl", "Layer", True), good[4]]))


def minimal(task: str, final: dict, lens: dict | None = None, limits: dict | None = None) -> dict:
    sections = [{"id": m, "title": "ICL layer" if m == "icl" else m, "role": "layer", "module": m,
                 "per_layer": m == "icl", "layers": {"count": 2, "heads": 1}, "stages": []}
                for m in ("input", "icl", "output")]
    structure = {"task": task, "inputs": {}, "final": final, "limits": limits or {"max_features": 4},
                 "modules": {m: {"description": m} for m in ("input", "icl", "output")}, "sections": sections}
    if lens is not None:
        structure["logit_lens"] = {"section": "icl", "source": "final_head", **lens}
    return structure


def test_validate_structure_checks_the_readout_keys_of_the_task():
    regression = {k: k for k in ("pred", "median", "lower", "upper", "quantiles", "r2", "rmse")}
    ranks = {**{k: 2 for k in regression}, "q_{layer}": 3, "p_0": 2, "p_1": 2}
    assert validate_structure(minimal("regression", regression), [], ranks) == []
    errors = validate_structure(minimal("regression", {"probs": "pred", "pred": "pred", "accuracy": "pred"}), [], ranks)
    assert any("final: no 'quantiles' (regression)" in e for e in errors)
    errors = validate_structure(minimal("regression", regression, {"pred": "p_{layer}"}), [], ranks)
    assert any("logit_lens: no 'r2' (regression)" in e for e in errors)
    assert any("unknown task 'ranking'" in e for e in validate_structure(minimal("ranking", regression), [], ranks))


def test_validate_structure_enforces_the_global_feature_cap():
    final = {"probs": "p", "pred": "p", "accuracy": "p"}
    errors = validate_structure(minimal("classification", final, limits={"max_features": MAX_FEATURES + 1}), [], {"p": 1})
    assert any("the global feature cap" in e for e in errors)


def test_per_layer_titles_may_name_a_part():
    final = {"probs": "p", "pred": "p", "accuracy": "p"}
    structure = minimal("classification", final)
    structure["sections"].insert(1, {"id": "c", "title": "Compression layer · columns", "role": "layer",
                                     "module": "compression", "per_layer": True, "layers": {"count": 1, "heads": 1},
                                     "stages": []})
    structure["modules"]["compression"] = {"description": "c"}
    assert validate_structure(structure, [], {"p": 1}) == []
    structure["sections"][1]["title"] = "Compression block"
    assert any("is titled 'Compression layer'" in e for e in validate_structure(structure, [], {"p": 1}))


def test_validate_explanations():
    good = {"source": "paper", "label": "Paper §3", "url": "https://arxiv.org/abs/1"}
    structure = {"summary": "a model", "sections": [{"id": "a", "explanation": "does a", "references": [good]}]}
    assert validate_explanations(structure) == []
    structure = {"sections": [{"id": "a", "explanation": " ", "references": []},
                              {"id": "b", "explanation": "b", "references": [{**good, "source": "tweet"}]},
                              {"id": "c", "explanation": "c", "references": [{**good, "url": "ftp://x"}]}]}
    errors = validate_explanations(structure)
    assert errors == ["no summary", "section a: no explanation", "section a: no references",
                      "section b: unknown reference source 'tweet'",
                      "section c: reference 'Paper §3' needs a label and an https url"]
