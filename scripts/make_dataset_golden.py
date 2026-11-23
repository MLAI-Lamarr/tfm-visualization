"""Golden samples for the TypeScript dataset code (web/src/lib/datasets/*.test.ts), drawn by the
Python reference: PRNG draws, csv specs over datasets/penguins.csv with every option (classification
and regression), and synthetic specs (the built-in ones from datasets/ plus SYNTHETIC: derived features,
random draws inside expressions, every option, a regression target).

    uv run python scripts/make_dataset_golden.py

Writes tests/fixtures/datasets_golden.json. tests/test_csv.py checks that Python still draws
exactly these samples, so a change to the draw order needs a deliberate regeneration (and the
same change in TypeScript).
"""
import json
import math

from tfm_viz import FIXTURES_DIR, ROOT
from tfm_viz.datasets import draw_sample, parse_spec
from tfm_viz.datasets.prng import Rng

GOLDEN = FIXTURES_DIR / "datasets_golden.json"
CSV = "datasets/penguins.csv"
BASE = {"source": "csv", "file": "penguins.csv", "target": "species", "exclude": ["island", "sex", "year"]}
CASES = {
    "defaults": {},
    "balanced": {"balanced": True, "rows": 45, "train_size": 30},
    "noise": {"label_noise": 0.25, "seed": 11},
    "missing": {"missing": 0.2, "rows": 30, "train_size": 20},
    "all": {"balanced": True, "label_noise": 0.1, "missing": 0.1, "rows": 36, "train_size": 24, "seed": 4294967295 - 2},
    "target_last": {"target": "year", "exclude": ["species", "island", "sex"]},
    "regression": {"task": "regression", "target": "body_mass_g", "exclude": ["species", "island", "sex"]},
    "regression_missing": {"task": "regression", "target": "flipper_length_mm", "exclude": ["species", "island", "sex"],
                           "missing": 0.15, "rows": 40, "train_size": 28, "seed": 3},
}
SYNTHETIC = {
    "derived": {"source": "synthetic", "title": "Derived",
                "features": [{"name": "a", "value": "normal(0, 1)"}, {"name": "b", "value": "a * 2 + uniform(-0.5, 0.5)"},
                             {"name": "c", "value": "integer(1, 4) + sin(a)"}],
                "label": "bin(a + b + normal(0, 0.3), -1, 1)", "classes": ["low", "mid", "high"],
                "label_noise": 0.1, "missing": 0.1, "seed": 9},
    "balanced": {"source": "synthetic", "title": "Balanced",
                 "features": [{"name": "x1", "value": "uniform(-1, 1)"}, {"name": "x2", "value": "exp(uniform(-2, 1))"}],
                 "label": "x1 > 0.6 or x2 > 2.5", "classes": ["no", "yes"], "balanced": True, "rows": 40, "train_size": 30},
    "regression_derived": {"source": "synthetic", "task": "regression", "title": "Regression",
                           "features": [{"name": "a", "value": "normal(0, 1)"}, {"name": "b", "value": "a ^ 2 + uniform(0, 1)"}],
                           "label": "exp(a / 2) - b + normal(0, 0.2)", "missing": 0.1, "rows": 30, "train_size": 20, "seed": 5},
}
BUILT_IN = ["linear", "xor", "circle", "int_sum", "sine", "linear_reg"]
SEEDS = 3


def cell(v: float) -> float | None:
    return None if math.isnan(v) else v


def golden() -> dict:
    text = (ROOT / CSV).read_text(encoding="utf-8")
    prng = {}
    for seed in (0, 42, 2**32 - 1):
        rng = Rng(seed)
        prng[str(seed)] = {"next": [rng.next() for _ in range(8)],
                           "integer": [rng.integer(-3, 3) for _ in range(8)],
                           "below": [rng.below(7) for _ in range(8)],
                           "normal": [rng.normal(1, 2) for _ in range(4)],
                           "shuffle": rng.shuffle(list(range(10)))}
    cases = []
    specs = {name: BASE | options for name, options in CASES.items()}
    specs |= {name: json.loads((ROOT / "datasets" / f"{name}.json").read_text(encoding="utf-8")) for name in BUILT_IN}
    specs |= SYNTHETIC
    for name, raw in specs.items():
        spec = parse_spec(name, raw, lambda _: text)
        samples = []
        for s in range(spec.seed, spec.seed + SEEDS):
            rows, labels = draw_sample(spec, s)
            samples.append({"seed": s, "rows": [[cell(v) for v in r] for r in rows], "labels": labels})
        cases.append({"name": name, "spec": raw, "task": spec.task, "rows": spec.rows, "train_size": spec.train_size,
                      "class_names": spec.class_names, "samples": samples})
    return {"about": __doc__.split("\n\n")[0], "csv": CSV, "prng": prng, "cases": cases}


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(golden(), ensure_ascii=False, allow_nan=False) + "\n")
    print(f"wrote {GOLDEN}")
