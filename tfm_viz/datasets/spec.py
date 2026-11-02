"""Dataset spec files: datasets/<name>.json (committed) and datasets/local/<name>.json (gitignored).

    {
      "source": "synthetic",               or "sklearn" (then "name": "iris" instead of the next three)
      "title": "XOR", "description": "...",
      "features": [{"name": "x1", "value": "uniform(-1, 1)"}, ...],   expressions; may use earlier features
      "label": "(x1 > 0) xor (x2 > 0)",    its value is the class index (true = 1, false = 0)
      "classes": ["same sign", "opposite signs"],
      "rows": 60, "train_size": 50, "samples": 20, "seed": 0,          optional, these are the defaults
      "label_noise": 0, "balanced": false, "missing": 0                optional
    }

label_noise: the fraction of rows whose label is replaced by a random other class (after balancing);
balanced: every class gets rows / k rows (rejection sampling); missing: the fraction of feature cells
set to NaN. The expression language is in tfm_viz.datasets.expr.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tfm_viz.datasets.expr import Expression, ExprError, valid_name

SOURCES = ("synthetic", "sklearn")
SKLEARN_DATASETS = ("iris", "wine", "breast_cancer")
COMMON_KEYS = {"source", "title", "description", "rows", "train_size", "samples", "seed",
               "label_noise", "balanced", "missing"}
SOURCE_KEYS = {"synthetic": {"features", "label", "classes"}, "sklearn": {"name"}}
DEFAULTS = {"rows": 60, "train_size": 50, "samples": 20, "seed": 0,
            "label_noise": 0.0, "balanced": False, "missing": 0.0}
MAX_CLASSES = 10  # TabPFN v1's limit; the app checks the model's own limits again


class SpecError(ValueError):
    pass


@dataclass
class Spec:
    name: str
    source: str
    title: str
    description: str
    rows: int
    train_size: int
    samples: int
    seed: int
    label_noise: float
    balanced: bool
    missing: float
    raw: dict[str, Any]
    # synthetic
    features: list[tuple[str, Expression]] = field(default_factory=list)
    label: Expression | None = None
    classes: list[str] = field(default_factory=list)
    # sklearn
    dataset: str = ""

    @property
    def group(self) -> str:
        return "synthetic" if self.source == "synthetic" else "real"

    @property
    def formula(self) -> str | None:
        return f"y = {self.label.source}" if self.label else None


def _get(raw: dict, key: str, kind: type | tuple[type, ...], what: str):
    value = raw.get(key, DEFAULTS.get(key))
    if value is None:
        raise SpecError(f"missing '{key}'")
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        raise SpecError(f"'{key}' must be {what}, got {value!r}")
    return value


def _fraction(raw: dict, key: str) -> float:
    value = float(_get(raw, key, (int, float), "a number"))
    if not 0 <= value < 1:
        raise SpecError(f"'{key}' must be in [0, 1), got {value}")
    return value


def parse_spec(name: str, raw: Any) -> Spec:
    """Validate a spec's JSON content; raises SpecError naming the problem."""
    if not isinstance(raw, dict):
        raise SpecError("a spec is a JSON object")
    source = raw.get("source")
    if source not in SOURCES:
        raise SpecError(f"'source' must be one of {', '.join(SOURCES)}, got {source!r}")
    unknown = set(raw) - COMMON_KEYS - SOURCE_KEYS[source]
    if unknown:
        raise SpecError(f"unknown keys for source '{source}': {', '.join(sorted(unknown))}")

    rows = _get(raw, "rows", int, "an integer")
    train_size = _get(raw, "train_size", int, "an integer")
    samples = _get(raw, "samples", int, "an integer")
    seed = _get(raw, "seed", int, "an integer")
    if samples < 1:
        raise SpecError(f"'samples' must be >= 1, got {samples}")
    if not 0 <= seed < 2**32:
        raise SpecError(f"'seed' must be in [0, 2^32), got {seed}")
    spec = Spec(name=name, source=source, title=_get(raw, "title", str, "a string"),
                description=raw.get("description", ""), rows=rows, train_size=train_size, samples=samples,
                seed=seed, label_noise=_fraction(raw, "label_noise"), balanced=_get(raw, "balanced", bool, "true or false"),
                missing=_fraction(raw, "missing"), raw=raw)
    if not isinstance(spec.description, str):
        raise SpecError("'description' must be a string")

    if source == "synthetic":
        features = _get(raw, "features", list, "a list of {name, value}")
        if not features:
            raise SpecError("'features' is empty")
        names: list[str] = []
        for i, feature in enumerate(features):
            if not isinstance(feature, dict) or set(feature) != {"name", "value"}:
                raise SpecError(f"feature {i + 1} must be {{\"name\": ..., \"value\": ...}}")
            fname, value = feature["name"], feature["value"]
            if not isinstance(fname, str) or not valid_name(fname):
                raise SpecError(f"feature {i + 1}: {fname!r} is not a valid name (letters, digits, _; no function name)")
            if fname in names:
                raise SpecError(f"feature name {fname!r} repeats")
            if not isinstance(value, str):
                raise SpecError(f"feature {fname}: 'value' must be an expression string")
            try:
                spec.features.append((fname, Expression(value, names)))
            except ExprError as e:
                raise SpecError(f"feature {fname}: {e}") from None
            names.append(fname)
        try:
            spec.label = Expression(_get(raw, "label", str, "an expression string"), names)
        except ExprError as e:
            raise SpecError(f"label: {e}") from None
        classes = _get(raw, "classes", list, "a list of class names")
        if not all(isinstance(c, str) and c for c in classes) or len(set(classes)) != len(classes):
            raise SpecError("'classes' must be distinct non-empty strings")
        spec.classes = classes
        check_classes(spec, len(classes))
    else:
        spec.dataset = _get(raw, "name", str, "a string")
        if spec.dataset not in SKLEARN_DATASETS:
            raise SpecError(f"unknown sklearn dataset {spec.dataset!r} (known: {', '.join(SKLEARN_DATASETS)})")
    return spec


def check_classes(spec: Spec, k: int) -> None:
    """Size checks that need the class count: every class must fit into train and test."""
    if not 2 <= k <= MAX_CLASSES:
        raise SpecError(f"needs 2 to {MAX_CLASSES} classes, got {k}")
    test_size = spec.rows - spec.train_size
    if spec.train_size < k or test_size < k:
        raise SpecError(f"every class must appear in train and test: with {k} classes, train_size "
                        f"({spec.train_size}) and rows - train_size ({test_size}) must both be >= {k}")


def load_spec(path: Path) -> Spec:
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise SpecError(f"{path.name}: invalid JSON: {e}") from None
    try:
        return parse_spec(path.stem, raw)
    except SpecError as e:
        raise SpecError(f"{path.name}: {e}") from None
