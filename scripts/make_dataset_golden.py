"""Golden samples for the TypeScript dataset code (web/src/lib/datasets/*.test.ts), drawn by the
Python reference: PRNG draws, and csv specs over datasets/penguins.csv with every option.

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
}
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
    for name, options in CASES.items():
        raw = BASE | options
        spec = parse_spec(name, raw, lambda _: text)
        samples = []
        for s in range(spec.seed, spec.seed + SEEDS):
            rows, labels = draw_sample(spec, s)
            samples.append({"seed": s, "rows": [[cell(v) for v in r] for r in rows], "labels": labels})
        cases.append({"name": name, "spec": raw, "rows": spec.rows, "train_size": spec.train_size,
                      "class_names": spec.class_names, "samples": samples})
    return {"about": __doc__.split("\n\n")[0], "csv": CSV, "prng": prng, "cases": cases}


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(golden(), ensure_ascii=False, allow_nan=False) + "\n")
    print(f"wrote {GOLDEN}")
