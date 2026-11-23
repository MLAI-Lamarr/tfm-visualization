"""Dataset specs: the PRNG (golden values from the JavaScript reference mulberry32), the
expression language, sampling rules (balance, every class in train and test, noise, missing) and
every committed spec."""
import json
import math

import pytest

from tfm_viz import FIXTURES_DIR
from tfm_viz.datasets import catalog, draw_sample, parse_spec, preset
from tfm_viz.datasets.expr import Expression, ExprError
from tfm_viz.datasets.prng import Rng
from tfm_viz.datasets.spec import MAX_ROWS, SpecError

# node: mulberry32(seed) from github.com/bryc/code (jshash/PRNGs.md), first 3 draws
GOLDEN = {
    0: [0.26642920868471265, 0.0003297457005828619, 0.2232720274478197],
    1: [0.6270739405881613, 0.002735721180215478, 0.5274470399599522],
    4294967295: [0.8964226141106337, 0.189478256739676, 0.7156526781618595],
}


def synthetic(**overrides) -> dict:
    spec = {"source": "synthetic", "title": "T",
            "features": [{"name": "x1", "value": "uniform(-1, 1)"}, {"name": "x2", "value": "uniform(-1, 1)"}],
            "label": "x1 + x2 > 0", "classes": ["no", "yes"], "samples": 3}
    return spec | overrides


@pytest.mark.parametrize("seed", sorted(GOLDEN))
def test_prng_matches_javascript(seed):
    rng = Rng(seed)
    assert [rng.next() for _ in range(3)] == GOLDEN[seed]


def test_prng_derived_draws():
    rng = Rng(7)
    assert all(-2 <= rng.integer(-2, 2) <= 2 for _ in range(1000))
    assert {Rng(s).integer(0, 1) for s in range(50)} == {0, 1}
    assert sorted(Rng(3).shuffle(list(range(10)))) == list(range(10))
    zs = [rng.normal(1, 2) for _ in range(4000)]
    assert abs(sum(zs) / len(zs) - 1) < 0.15


EXPR_CASES = json.loads((FIXTURES_DIR / "expr_cases.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", EXPR_CASES, ids=lambda c: c["source"] or "(empty)")
def test_shared_expression_case(case):
    """tests/fixtures/expr_cases.json, also run by web/src/lib/datasets/expr.test.ts"""
    variables = case.get("variables", {})
    rng = Rng(0)
    if "error" in case:
        with pytest.raises(ExprError) as info:
            Expression(case["source"], list(variables))(variables, rng)
        assert (info.value.code, info.value.position) == (case["error"]["code"], case["error"]["position"]), str(info.value)
        return
    value = Expression(case["source"], list(variables))(variables, rng)
    expected = float(case["value"])
    if math.isnan(expected):
        assert math.isnan(value)
    else:
        assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)
    fresh = Rng(0)
    for _ in range(case.get("draws", 0)):
        fresh.next()
    assert rng.next() == fresh.next(), "draws"


@pytest.mark.parametrize("overrides, message", [
    ({"source": "excel"}, "'source' must be one of"),
    ({"colour": 1}, "unknown keys"),
    ({"features": [{"name": "sin", "value": "1"}]}, "not a valid name"),
    ({"features": [{"name": "a", "value": "b"}, {"name": "b", "value": "1"}]}, "unknown name 'b'"),
    ({"label": "x1 +"}, "label:"),
    ({"classes": ["a"]}, "2 to 10 classes"),
    ({"classes": ["a", "a"]}, "distinct"),
    ({"rows": 60, "train_size": 59}, "every class must appear in train and test"),
    ({"label_noise": 1}, r"\[0, 1\)"),
    ({"balanced": 1}, "true or false"),
    ({"rows": "60"}, "an integer"),
    ({"rows": 101, "train_size": 90}, r"'rows' must be in \[2, 100\]"),
])
def test_spec_errors(overrides, message):
    with pytest.raises(SpecError, match=message):
        parse_spec("t", synthetic(**overrides))


def test_sampling_errors():
    with pytest.raises(SpecError, match="class index 0..1"):
        draw_sample(parse_spec("t", synthetic(label="x1 + x2")), 0)
    with pytest.raises(SpecError, match="too rare"):
        draw_sample(parse_spec("t", synthetic(label="x1 > 0.99999", balanced=True)), 0)
    with pytest.raises(SpecError, match="fewer than 2 rows"):
        draw_sample(parse_spec("t", synthetic(label="x1 > 0.9999")), 0)
    # iris has 150 rows, but no sample may have more than MAX_ROWS (test_csv covers "the source has only")
    with pytest.raises(SpecError, match=r"\[2, 100\]"):
        parse_spec("t", {"source": "sklearn", "name": "iris", "title": "I", "rows": 120, "train_size": 100})


def test_max_rows_is_allowed():
    spec = parse_spec("t", synthetic(rows=MAX_ROWS, train_size=MAX_ROWS - 10))
    assert len(draw_sample(spec, 0)[1]) == MAX_ROWS


def test_sampling_is_deterministic_and_seeded():
    spec = parse_spec("t", synthetic())
    assert draw_sample(spec, 5) == draw_sample(spec, 5)
    assert draw_sample(spec, 5) != draw_sample(spec, 6)


@pytest.mark.parametrize("train_size", [3, 30, 57])
def test_every_class_on_both_sides(train_size):
    spec = parse_spec("t", synthetic(label="bin(x1, -0.9, 0.9)", classes=["a", "b", "c"],
                                     train_size=train_size, balanced=False))
    for seed in range(20):
        rows, labels = draw_sample(spec, seed)
        assert len(rows) == 60
        assert set(labels[:train_size]) == set(labels[train_size:]) == {0, 1, 2}


def test_balanced_noise_and_missing():
    spec = parse_spec("t", synthetic(label="x1 > 0.8", balanced=True, rows=61, train_size=50))
    rows, labels = draw_sample(spec, 0)
    assert sorted(labels.count(c) for c in (0, 1)) == [30, 31]

    def pooled(**options) -> tuple[list[list[float]], list[int]]:
        """Four samples of MAX_ROWS rows, 400 rows in all"""
        spec = parse_spec("t", synthetic(rows=MAX_ROWS, train_size=MAX_ROWS // 2, **options))
        draws = [draw_sample(spec, seed) for seed in range(4)]
        return [r for rows, _ in draws for r in rows], [y for _, labels in draws for y in labels]

    clean = pooled()[1]
    rows, labels = pooled(label_noise=0.3)
    wrong = sum((r[0] + r[1] > 0) != bool(y) for r, y in zip(rows, labels))
    assert 0.2 < wrong / 400 < 0.4 and labels != clean

    rows, _ = pooled(missing=0.25)
    assert 0.18 < sum(math.isnan(v) for r in rows for v in r) / 800 < 0.32


def test_derived_features():
    spec = parse_spec("t", synthetic(features=[{"name": "a", "value": "integer(1, 3)"},
                                               {"name": "b", "value": "a * 10"}], label="b > 15"))
    rows, labels = draw_sample(spec, 0)
    assert all(b == 10 * a for a, b in rows)
    assert all(y == (b > 15) for (_, b), y in zip(rows, labels))


def test_local_specs_are_skipped_when_invalid(tmp_path):
    repo, local = tmp_path / "repo", tmp_path / "local"
    repo.mkdir()
    local.mkdir()
    (repo / "a.json").write_text(json.dumps(synthetic()))
    (local / "a.json").write_text(json.dumps(synthetic()))
    (local / "bad.json").write_text("{")
    (local / "rare.json").write_text(json.dumps(synthetic(label="x1 > 0.9999")))
    (local / "ok.json").write_text(json.dumps(synthetic()))
    specs, warnings = catalog(specs_dir=repo, local_dir=local)
    assert list(specs) == ["a", "ok"]
    assert len(warnings) == 3 and any("already taken" in w for w in warnings)
    (repo / "broken.json").write_text(json.dumps(synthetic(label="?")))
    with pytest.raises(SpecError, match="broken.json"):
        catalog(specs_dir=repo, local_dir=local)


COMMITTED, _ = catalog(local=False)


def test_catalog_order():
    # the app opens the first dataset of the chosen task
    assert [n for n, s in COMMITTED.items() if s.task == "classification"][0] == "iris"
    assert [n for n, s in COMMITTED.items() if s.task == "regression"][0] == "diabetes"
    groups = [s.group for s in COMMITTED.values()]
    assert groups == sorted(groups, key=lambda g: g != "real")


@pytest.mark.parametrize("name", sorted(COMMITTED))
def test_committed_preset(name):
    p = preset(COMMITTED[name])
    json.dumps(p, allow_nan=False)
    k, n = len(p["class_names"]), len(p["feature_names"])
    assert len(p["samples"]) > 1
    assert len({tuple(map(tuple, s["rows"])) for s in p["samples"]}) == len(p["samples"]), "samples repeat"
    for s in p["samples"]:
        train = p["train_size"]
        assert len(s["rows"]) == len(s["labels"]) and 0 < train < len(s["rows"])
        assert all(len(r) == n for r in s["rows"])
        if p["task"] == "regression":
            assert k == 0 and all(isinstance(v, float) and math.isfinite(v) for v in s["labels"])
            assert len(set(s["labels"][train:])) >= 2  # R² is defined
        else:
            assert set(s["labels"][:train]) == set(s["labels"][train:]) == set(range(k))


# --- regression -----------------------------------------------------------------------------------

def regression(**overrides) -> dict:
    spec = {"source": "synthetic", "task": "regression", "title": "R",
            "features": [{"name": "x", "value": "uniform(-1, 1)"}], "label": "3 * x + normal(0, 0.1)", "samples": 3}
    return spec | overrides


@pytest.mark.parametrize("overrides, message", [
    ({"classes": ["a", "b"]}, "a regression spec has no 'classes'"),
    ({"label_noise": 0.1, "balanced": True}, "no 'balanced', 'label_noise'"),
    ({"task": "ranking"}, "'task' must be one of"),
    ({"rows": 10, "train_size": 9}, "at least 2 train and 2 test rows"),
    ({"train_size": 1, "rows": 5}, "at least 2 train and 2 test rows"),
])
def test_regression_spec_errors(overrides, message):
    with pytest.raises(SpecError, match=message):
        parse_spec("r", regression(**overrides))


def test_sklearn_dataset_task_must_match():
    with pytest.raises(SpecError, match="'diabetes' is a regression dataset"):
        parse_spec("d", {"source": "sklearn", "name": "diabetes", "title": "D"})
    with pytest.raises(SpecError, match="'iris' is a classification dataset"):
        parse_spec("d", {"source": "sklearn", "name": "iris", "title": "D", "task": "regression"})


def test_regression_sample():
    """The label is the target; the split takes the shuffled order's first rows - train_size as test."""
    spec = parse_spec("r", regression(rows=20, train_size=15, missing=0.2))
    rows, targets = draw_sample(spec, 4)
    assert len(rows) == len(targets) == 20 and len(set(targets)) == 20
    assert all(abs(t - 3 * r[0]) < 1 or math.isnan(r[0]) for r, t in zip(rows, targets))
    assert any(math.isnan(r[0]) for r in rows)
    assert draw_sample(spec, 4) == (rows, targets) and draw_sample(spec, 5)[1] != targets
    assert spec.class_names == [] and spec.formula == "y = 3 * x + normal(0, 0.1)"


def test_regression_label_must_be_finite():
    spec = parse_spec("r", regression(label="log(x)"))
    with pytest.raises(SpecError, match="the target must be a finite number"):
        draw_sample(spec, 0)
