"""The datasets offered in the web app, defined by spec files (see tfm_viz.datasets.spec).

datasets/*.json are committed and must be valid; datasets/local/*.json are your own (gitignored),
skipped with a warning when invalid. `preset()` turns a spec into the JSON the frontend loads.
"""
import math
from pathlib import Path

from tfm_viz import ROOT
from tfm_viz.datasets.sampler import class_names, draw_sample, feature_names
from tfm_viz.datasets.spec import Spec, SpecError, load_spec, parse_spec

SPECS_DIR = ROOT / "datasets"
LOCAL_DIR = SPECS_DIR / "local"

__all__ = ["Spec", "SpecError", "catalog", "parse_spec", "preset", "draw_sample", "index_entry", "SPECS_DIR", "LOCAL_DIR"]


def _ordered(specs: list[Spec]) -> dict[str, Spec]:
    """Real datasets first, then synthetic ones, each by name."""
    return {s.name: s for s in sorted(specs, key=lambda s: (s.group != "real", s.name))}


def catalog(local: bool = True, specs_dir: Path = SPECS_DIR, local_dir: Path = LOCAL_DIR) -> tuple[dict[str, Spec], list[str]]:
    """Every dataset spec, plus warnings for the skipped local ones. A committed spec that doesn't
    load raises SpecError."""
    specs = [load_spec(p) for p in sorted(specs_dir.glob("*.json"))]
    warnings: list[str] = []
    if local and local_dir.is_dir():
        names = {s.name for s in specs}
        for path in sorted(local_dir.glob("*.json")):
            try:
                spec = load_spec(path)
                if spec.name in names:
                    raise SpecError(f"{path.name}: the name '{spec.name}' is already taken by datasets/{spec.name}.json")
                preset(spec)  # sampling errors show up only when drawing
                specs.append(spec)
            except SpecError as e:
                warnings.append(f"skipped datasets/local/{e}")
    return _ordered(specs), warnings


def _cell(v: float) -> float | None:
    return None if math.isnan(v) else round(v, 4)


def preset(spec: Spec) -> dict:
    """The JSON the frontend loads for a dataset: names, display info and the pre-drawn samples
    (sample i uses seed + i). Missing cells are null (JSON has no NaN)."""
    samples = []
    for s in range(spec.seed, spec.seed + spec.samples):
        try:
            rows, labels = draw_sample(spec, s)
        except SpecError as e:
            raise SpecError(f"{spec.name}.json, sample seed {s}: {e}") from None
        samples.append({"seed": s, "rows": [[_cell(v) for v in row] for row in rows], "labels": labels})
    return {
        "name": spec.name,
        "title": spec.title,
        "description": spec.description,
        "group": spec.group,
        "formula": spec.formula,
        "spec": spec.raw,
        "feature_names": feature_names(spec),
        "class_names": class_names(spec),
        "train_size": spec.train_size,
        "samples": samples,
    }


def index_entry(spec: Spec) -> dict:
    return {"name": spec.name, "title": spec.title, "group": spec.group}
