"""Dataset spec files: datasets/<name>.json (committed) and datasets/local/<name>.json (gitignored).

    {
      "source": "synthetic",               or "sklearn" / "csv", see below
      "title": "XOR", "description": "...",
      "features": [{"name": "x1", "value": "uniform(-1, 1)"}, ...],   expressions; may use earlier features
      "label": "(x1 > 0) xor (x2 > 0)",    its value is the class index (true = 1, false = 0)
      "classes": ["same sign", "opposite signs"],
      "rows": 60, "train_size": 50, "samples": 20, "seed": 0,          optional, these are the defaults
                                                                       (rows: at most MAX_ROWS = 100)
      "label_noise": 0, "balanced": false, "missing": 0                optional
    }

"task": "classification" (the default) or "regression". A regression spec's label is the target (any
finite number), it has no "classes", "label_noise" or "balanced"; train_size and rows - train_size
must both be at least 2 (R² needs two test targets).

"sklearn": "name": "iris" instead of features / label / classes (SKLEARN_DATASETS: each has a task,
which must be the spec's: diabetes is regression).
"csv": "file": "penguins.csv" (next to the spec), optional "target" (default: the last column) and
"exclude" (column names), title (default: the file name). Its rows / train_size default to
min(60, usable rows) and rows - max(10, classes) (regression: rows - 10). A CSV without a spec of the same name is a
dataset with these defaults. The CSV rules are in tfm_viz.datasets.csvfile.

label_noise: the fraction of rows whose label is replaced by a random other class (after balancing);
balanced: every class gets rows / k rows (rejection sampling); missing: the fraction of feature cells
set to NaN. The expression language is in tfm_viz.datasets.expr.
"""
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from tfm_viz.datasets.csvfile import MAX_CLASSES, CsvError, Table, read_table
from tfm_viz.datasets.errors import SpecError
from tfm_viz.datasets.expr import Expression, ExprError, valid_name

SOURCES = ("synthetic", "sklearn", "csv")
TASKS = ("classification", "regression")
SKLEARN_DATASETS = {"iris": "classification", "wine": "classification", "breast_cancer": "classification",
                    "diabetes": "regression"}
COMMON_KEYS = {"source", "title", "description", "task", "rows", "train_size", "samples", "seed",
               "label_noise", "balanced", "missing"}
CLASSIFICATION_KEYS = {"classes", "label_noise", "balanced"}
MIN_REGRESSION_SIDE = 2  # train and test rows of a regression sample
SOURCE_KEYS = {"synthetic": {"features", "label", "classes"}, "sklearn": {"name"},
               "csv": {"file", "target", "exclude"}}
DEFAULTS = {"rows": 60, "train_size": 50, "samples": 20, "seed": 0,
            "label_noise": 0.0, "balanced": False, "missing": 0.0}
CSV_ROWS = 60
# The web app runs every row through the model at once and shows rows x rows attention maps
# per layer and head, so a sample stays small (TabPFN v1 itself takes up to 1024 rows).
MAX_ROWS = 100
CSV_MIN_TEST = 10

__all__ = ["Spec", "SpecError", "CsvError", "parse_spec", "load_spec", "check_classes", "check_sizes", "MAX_CLASSES",
           "MAX_ROWS", "TASKS"]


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
    task: str = "classification"
    # synthetic
    features: list[tuple[str, Expression]] = field(default_factory=list)
    label: Expression | None = None
    classes: list[str] = field(default_factory=list)
    # sklearn and csv: the rows to sample from
    table: Table | None = None

    @property
    def group(self) -> str:
        return "synthetic" if self.source == "synthetic" else "real"

    @property
    def formula(self) -> str | None:
        return f"y = {self.label.source}" if self.label else None

    @property
    def feature_names(self) -> list[str]:
        return self.table.feature_names if self.table else [n for n, _ in self.features]

    @property
    def class_names(self) -> list[str]:
        return self.table.class_names if self.table else self.classes

    @property
    def regression(self) -> bool:
        return self.task == "regression"


@cache
def sklearn_table(name: str) -> Table:
    from tfm_viz.data import DATASETS
    bunch = DATASETS[name]()
    if SKLEARN_DATASETS[name] == "regression":
        return Table(features=bunch.data.astype(np.float64), labels=bunch.target.astype(np.float64),
                     feature_names=[str(f) for f in bunch.feature_names], class_names=[], dropped=0)
    labels = np.unique(bunch.target, return_inverse=True)[1]
    return Table(features=bunch.data.astype(np.float64), labels=labels,
                 feature_names=[str(f) for f in bunch.feature_names],
                 class_names=[str(c) for c in bunch.target_names], dropped=0)


def _get(raw: dict, key: str, kind: type | tuple[type, ...], what: str, default: Any = None):
    value = raw.get(key, DEFAULTS.get(key, default))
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


def _csv_table(raw: dict, read: Callable[[str], str] | None, task: str) -> Table:
    file = _get(raw, "file", str, "a file name")
    if "/" in file or "\\" in file or file.startswith(".") or not file.lower().endswith(".csv"):
        raise SpecError(f"'file' must be a .csv file next to the spec, got {file!r}")
    target = raw.get("target")
    if target is not None and not isinstance(target, str):
        raise SpecError("'target' must be a column name")
    exclude = raw.get("exclude", [])
    if not isinstance(exclude, list) or not all(isinstance(c, str) for c in exclude):
        raise SpecError("'exclude' must be a list of column names")
    if read is None:
        raise SpecError("a csv spec needs its file")
    try:
        text = read(file)
    except OSError as e:
        raise SpecError(f"can't read {file}: {e.strerror or e}") from None
    try:
        return read_table(text, target, exclude, task)
    except CsvError as e:
        raise CsvError(e.code, f"{file}: {e}", **e.params) from None


def parse_spec(name: str, raw: Any, read: Callable[[str], str] | None = None) -> Spec:
    """Validate a spec's JSON content; raises SpecError naming the problem. `read(file)` returns
    the text of a file next to the spec (csv sources)."""
    if not isinstance(raw, dict):
        raise SpecError("a spec is a JSON object")
    source = raw.get("source")
    if source not in SOURCES:
        raise SpecError(f"'source' must be one of {', '.join(SOURCES)}, got {source!r}")
    unknown = set(raw) - COMMON_KEYS - SOURCE_KEYS[source]
    if unknown:
        raise SpecError(f"unknown keys for source '{source}': {', '.join(sorted(unknown))}")
    task = raw.get("task", "classification")
    if task not in TASKS:
        raise SpecError(f"'task' must be one of {', '.join(TASKS)}, got {task!r}")
    if task == "regression" and (wrong := sorted(CLASSIFICATION_KEYS & set(raw))):
        raise SpecError(f"a regression spec has no {', '.join(repr(k) for k in wrong)} (classification only)")

    table = None
    if source == "csv":
        table = _csv_table(raw, read, task)
    elif source == "sklearn":
        dataset = _get(raw, "name", str, "a string")
        if dataset not in SKLEARN_DATASETS:
            raise SpecError(f"unknown sklearn dataset {dataset!r} (known: {', '.join(SKLEARN_DATASETS)})")
        if SKLEARN_DATASETS[dataset] != task:
            raise SpecError(f"sklearn dataset {dataset!r} is a {SKLEARN_DATASETS[dataset]} dataset, the spec's "
                            f"task is {task}")
        table = sklearn_table(dataset)

    if source == "csv":
        k, n = len(table.class_names), len(table.labels)
        rows = _get(raw, "rows", int, "an integer", min(CSV_ROWS, n)) if "rows" in raw else min(CSV_ROWS, n)
        need = MIN_REGRESSION_SIDE if task == "regression" else k
        default_train = rows - max(CSV_MIN_TEST, k)
        if "train_size" not in raw and default_train < need:
            what = "regression" if task == "regression" else f"{k} classes"
            raise CsvError("too_few_rows", f"{n} usable rows are too few for {what}: need at least "
                           f"{need + max(CSV_MIN_TEST, k)} (or set rows and train_size)", rows=n)
        train_size = _get(raw, "train_size", int, "an integer") if "train_size" in raw else default_train
        title = _get(raw, "title", str, "a string", raw.get("file", name).rsplit(".", 1)[0])
    else:
        rows = _get(raw, "rows", int, "an integer")
        train_size = _get(raw, "train_size", int, "an integer")
        title = _get(raw, "title", str, "a string")
    if not 2 <= rows <= MAX_ROWS:
        raise SpecError(f"'rows' must be in [2, {MAX_ROWS}], got {rows}")
    samples = _get(raw, "samples", int, "an integer")
    seed = _get(raw, "seed", int, "an integer")
    if samples < 1:
        raise SpecError(f"'samples' must be >= 1, got {samples}")
    if not 0 <= seed < 2**32:
        raise SpecError(f"'seed' must be in [0, 2^32), got {seed}")
    spec = Spec(name=name, source=source, title=title, description=raw.get("description", ""), rows=rows,
                train_size=train_size, samples=samples, seed=seed, label_noise=_fraction(raw, "label_noise"),
                balanced=_get(raw, "balanced", bool, "true or false"), missing=_fraction(raw, "missing"),
                raw=raw, table=table, task=task)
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
        if task == "classification":
            classes = _get(raw, "classes", list, "a list of class names")
            if not all(isinstance(c, str) and c for c in classes) or len(set(classes)) != len(classes):
                raise SpecError("'classes' must be distinct non-empty strings")
            spec.classes = classes
    check_sizes(spec)
    if table is not None and spec.rows > len(table.labels):
        raise SpecError(f"the source has only {len(table.labels)} rows, the spec asks for {spec.rows}")
    if spec.balanced and spec.rows // len(spec.class_names) < 2:  # classification only (checked above)
        raise SpecError(f"balanced: {spec.rows} rows give fewer than 2 per class for {len(spec.class_names)} classes")
    return spec


def check_sizes(spec: Spec) -> None:
    """Size checks of the task: every class in train and test, or two rows on each side (regression)."""
    if not spec.regression:
        check_classes(spec, len(spec.class_names))
        return
    test_size = spec.rows - spec.train_size
    if spec.train_size < MIN_REGRESSION_SIDE or test_size < MIN_REGRESSION_SIDE:
        raise SpecError(f"regression needs at least {MIN_REGRESSION_SIDE} train and {MIN_REGRESSION_SIDE} test rows: "
                        f"train_size ({spec.train_size}) and rows - train_size ({test_size})")


def check_classes(spec: Spec, k: int) -> None:
    """Size checks that need the class count: every class must fit into train and test."""
    if not 2 <= k <= MAX_CLASSES:
        raise SpecError(f"needs 2 to {MAX_CLASSES} classes, got {k}")
    test_size = spec.rows - spec.train_size
    if spec.train_size < k or test_size < k:
        raise SpecError(f"every class must appear in train and test: with {k} classes, train_size "
                        f"({spec.train_size}) and rows - train_size ({test_size}) must both be >= {k}")


def load_spec(path: Path) -> Spec:
    """A spec file, or a CSV file on its own (a csv spec with the defaults)."""
    if path.suffix.lower() == ".csv":
        raw: Any = {"source": "csv", "file": path.name}
    else:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise SpecError(f"{path.name}: invalid JSON: {e}") from None
    try:
        return parse_spec(path.stem, raw, lambda file: (path.parent / file).read_text(encoding="utf-8"))
    except CsvError as e:
        raise CsvError(e.code, f"{path.name}: {e}", **e.params) from None
    except SpecError as e:
        raise SpecError(f"{path.name}: {e}") from None
