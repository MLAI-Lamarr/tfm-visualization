"""Contract between the exporters and the web frontend: every model's view spec only names
graph inputs and outputs that exist, with the rank its renderer expects, and every renderer
has a component in web/."""
import pytest
import torch

from tfm_viz import ROOT
from tfm_viz.data import PRESETS, preset
from tfm_viz.exporters import REGISTRY
from tfm_viz.view import RENDERERS, validate_view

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
    assert len(p["rows"]) == len(p["labels"]) and 0 < p["train_size"] < len(p["rows"])
    assert all(len(r) == len(p["feature_names"]) for r in p["rows"])
    assert set(p["labels"]) <= set(range(len(p["class_names"])))
