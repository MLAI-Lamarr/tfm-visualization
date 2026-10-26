"""Contract between the exporters and the web frontend: every model's view spec only names
graph inputs and outputs that exist, with the rank its renderer expects, and every renderer
has a component in web/."""
import pytest
import torch

from tfm_viz import ROOT
from tfm_viz.data import PRESETS, preset
from tfm_viz.exporters import REGISTRY
from tfm_viz.view import RENDERERS, stage, validate_view

RENDERER_DIR = ROOT / "web" / "src" / "lib" / "renderers"


@pytest.mark.parametrize("model", sorted(REGISTRY))
def test_view_matches_graph(model):
    spec = REGISTRY[model].build()
    assert "view" in spec.metadata, f"{model} exporter writes no view spec"
    with torch.no_grad():
        outputs = spec.module(*spec.sample_inputs.values())
    ranks = {name: t.ndim for name, t in zip(spec.output_names, outputs)}
    assert validate_view(spec.metadata["view"], spec.input_names, ranks) == []


@pytest.mark.parametrize("renderer", sorted(RENDERERS))
def test_renderer_has_component(renderer):
    assert (RENDERER_DIR / f"{renderer}.svelte").exists()


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset(name):
    p = preset(name)
    assert len(p["samples"]) > 1
    assert len({tuple(map(tuple, s["rows"])) for s in p["samples"]}) == len(p["samples"]), "samples repeat"
    for s in p["samples"]:
        assert len(s["rows"]) == len(s["labels"]) and 0 < p["train_size"] < len(s["rows"])
        assert all(len(r) == len(p["feature_names"]) for r in s["rows"])
        assert set(s["labels"]) <= set(range(len(p["class_names"])))


def test_validate_view_rejects_bad_stages():
    s = stage("b", "B", "out", "RowMatrix", residual_from="later",
              breakdown=[stage("x", "X", "missing", "RowMatrix"), stage("y", "Y", "out", "HeadMatrix")])
    view = {"inputs": {}, "layers": {"count": 1, "heads": 1, "accuracy": "acc", "probs": "out"},
            "final": {"probs": "out", "pred": "acc", "accuracy": "acc"},
            "sections": [{"id": "s", "title": "S", "per_layer": False,
                          "stages": [s, stage("later", "L", "out", "RowMatrix")]}]}
    errors = validate_view(view, [], {"out": 3, "acc": 1})
    assert any("residual from 'later'" in e for e in errors)
    assert any("'missing' is not a graph output" in e for e in errors)
    assert any("'out' has rank 3, its renderer needs 4" in e for e in errors)
