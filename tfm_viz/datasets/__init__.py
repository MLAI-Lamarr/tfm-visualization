"""The datasets offered in the web app, defined by spec files (see tfm_viz.datasets.spec).

datasets/ is committed and must be valid; datasets/local/ holds your own (gitignored), skipped
with a warning when invalid. In both, a dataset is a <name>.json spec, or a <name>.csv that no spec
there refers to (a csv spec with the defaults). `preset()` turns a spec into the JSON the frontend
loads.
"""
import json
import math
from pathlib import Path

from tfm_viz import ROOT
from tfm_viz.datasets.errors import SpecError
from tfm_viz.datasets.sampler import draw_sample
from tfm_viz.datasets.spec import Spec, load_spec, parse_spec

SPECS_DIR = ROOT / "datasets"
LOCAL_DIR = SPECS_DIR / "local"

__all__ = ["Spec", "SpecError", "catalog", "parse_spec", "preset", "draw_sample", "index_entry", "SPECS_DIR", "LOCAL_DIR"]


def _ordered(specs: list[Spec]) -> dict[str, Spec]:
    """Real datasets first, then synthetic ones, each by name."""
    return {s.name: s for s in sorted(specs, key=lambda s: (s.group != "real", s.name))}


def spec_paths(folder: Path) -> list[Path]:
    """The specs of a folder: every .json, plus every .csv that no spec there names as its file."""
    specs = sorted(folder.glob("*.json"))
    used = {p.stem for p in specs}
    for p in specs:
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(raw, dict) and isinstance(raw.get("file"), str):
            used.add(raw["file"])
    csvs = [p for p in sorted(folder.glob("*.csv")) if p.name not in used and p.stem not in used]
    return sorted(specs + csvs, key=lambda p: p.stem)


def catalog(local: bool = True, specs_dir: Path = SPECS_DIR, local_dir: Path = LOCAL_DIR) -> tuple[dict[str, Spec], list[str]]:
    """Every dataset spec, plus warnings for the skipped local ones. A committed spec that doesn't
    load raises SpecError."""
    specs = [load_spec(p) for p in spec_paths(specs_dir)]
    warnings: list[str] = []
    if local and local_dir.is_dir():
        names = {s.name for s in specs}
        for path in spec_paths(local_dir):
            try:
                spec = load_spec(path)
                if spec.name in names:
                    raise SpecError(f"{path.name}: the name '{spec.name}' is already taken by a dataset in datasets/")
                preset(spec)  # sampling errors show up only when drawing
                specs.append(spec)
            except SpecError as e:
                warnings.append(f"skipped datasets/local/{e}")
    return _ordered(specs), warnings


def _cell(v: float) -> float | None:
    return None if math.isnan(v) else round(v, 4)


def preset(spec: Spec) -> dict:
    """The JSON the frontend loads for a dataset: names, display info and the pre-drawn samples
    (sample i uses seed + i). Missing cells are null (JSON has no NaN); "labels" are class indices, or
    the targets of a regression dataset (rounded like the cells); class_names is [] for regression."""
    samples = []
    for s in range(spec.seed, spec.seed + spec.samples):
        try:
            rows, labels = draw_sample(spec, s)
        except SpecError as e:
            raise SpecError(f"{spec.name}.json, sample seed {s}: {e}") from None
        labels = [_cell(v) for v in labels] if spec.regression else labels
        samples.append({"seed": s, "rows": [[_cell(v) for v in row] for row in rows], "labels": labels})
    return {
        "name": spec.name,
        "title": spec.title,
        "description": spec.description,
        "group": spec.group,
        "task": spec.task,
        "formula": spec.formula,
        "spec": spec.raw,
        "feature_names": spec.feature_names,
        "class_names": spec.class_names,
        "train_size": spec.train_size,
        "samples": samples,
    }


def index_entry(spec: Spec) -> dict:
    return {"name": spec.name, "title": spec.title, "group": spec.group, "task": spec.task}
