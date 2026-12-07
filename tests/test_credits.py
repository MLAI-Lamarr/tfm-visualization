"""Every published model is credited: the public site names its sources and ships its license files."""
import pytest

from tfm_viz.credits import MODEL_PACKAGES, credits
from tfm_viz.exporters import REGISTRY


def test_every_model_has_credits():
    assert set(MODEL_PACKAGES) == set(REGISTRY)


@pytest.mark.parametrize("model", sorted(REGISTRY))
def test_credits(model):
    entry = credits(model)
    assert entry["copyright"]
    for side in ("code", "weights"):
        assert entry[side]["url"].startswith("https://") and entry[side]["license"]
    assert {"LICENSE", "NOTICE"} <= set(entry["files"])
    if entry["weights"]["license"] != entry["code"]["license"]:
        # weights under another license than the code ship that license's text too
        assert "WEIGHTS_LICENSE" in entry["files"]
