"""Dataset specs: the PRNG (golden values from the JavaScript reference mulberry32), the
expression language, sampling rules (balance, every class in train and test, noise, missing) and
every committed spec."""
import json
import math
import re

import pytest

from tfm_viz.datasets import catalog, draw_sample, parse_spec, preset
from tfm_viz.datasets.expr import Expression, ExprError
from tfm_viz.datasets.prng import Rng
from tfm_viz.datasets.spec import SpecError

# node: mulberry32(seed) from github.com/bryc/code (jshash/PRNGs.md), first 3 draws
GOLDEN = {
    0: [0.26642920868471265, 0.0003297457005828619, 0.2232720274478197],
    1: [0.6270739405881613, 0.002735721180215478, 0.5274470399599522],
    4294967295: [0.8964226141106337, 0.189478256739676, 0.7156526781618595],
}


def ev(source: str, **env: float) -> float:
    return Expression(source, list(env))(env, Rng(0))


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


@pytest.mark.parametrize("source, expected", [
    ("1 + 2 * 3", 7), ("2 ^ 3 ^ 2", 512), ("-2 ^ 2", -4), ("2 ^ -1", 0.5), ("(1 + 2) * 3", 9),
    ("1 < 2", 1), ("1 >= 2", 0), ("not 1 == 2", 1), ("true xor false", 1), ("1 and 0 or 1", 1),
    ("true or false and false", 1), ("abs(-3) + sqrt(4) + floor(2.7) + ceil(0.2)", 8),
    ("min(3, 1, 2) + max(1, 5)", 6), ("bin(0.3, -0.5, 0.5)", 1), ("bin(-1, -0.5, 0.5)", 0),
    ("bin(0.5, -0.5, 0.5)", 2), ("cos(pi)", -1), ("log(e)", 1), ("1e-1 + .5", 0.6),
])
def test_expression_values(source, expected):
    assert ev(source) == pytest.approx(expected)


@pytest.mark.parametrize("source, check", [
    ("1 / 0", math.isinf), ("0 / 0", math.isnan), ("log(-1)", math.isnan), ("sqrt(-1)", math.isnan),
    ("(-8) ^ 0.5", math.isnan), ("exp(1000)", math.isinf), ("min(0 / 0, 1)", math.isnan),
])
def test_expression_follows_javascript(source, check):
    assert check(ev(source))


def test_expression_variables_and_random():
    assert ev("x1 ^ 2 + x2", x1=3, x2=1) == 10
    expr = Expression("uniform(0, 1) + normal(0, 1) * 0 + integer(5, 5)")
    rng = Rng(0)
    assert expr({}, rng) == pytest.approx(5 + GOLDEN[0][0])
    fresh = Rng(0)
    for _ in range(4):  # uniform 1 draw, normal 2, integer 1
        fresh.next()
    assert rng.next() == fresh.next()
    # no short circuit: the right side draws even when the left side decides
    rng_a, rng_b = Rng(1), Rng(1)
    Expression("true or uniform(0, 1) > 2")({}, rng_a)
    rng_b.next()
    assert rng_a.next() == rng_b.next()


@pytest.mark.parametrize("source, message", [
    ("x3 + 1", "unknown name 'x3'"), ("1 +", "unexpected"), ("(1", "expected ')'"),
    ("1 < 2 < 3", "don't chain"), ("sin", "is a function"), ("min(1)", "at least 2"),
    ("abs(1, 2)", "takes 1 arguments"), ("1 $ 2", "unexpected character '$'"), ("1 2", "unexpected '2'"),
])
def test_expression_errors(source, message):
    with pytest.raises(ExprError, match=re.escape(message)):
        Expression(source, ["x1"])


def test_random_argument_errors():
    for source in ("integer(0.5, 2)", "uniform(1, 0)", "normal(0, -1)", "bin(1, 2, 1)"):
        with pytest.raises(ExprError):
            Expression(source)({}, Rng(0))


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
    with pytest.raises(SpecError, match="only 150 rows"):
        draw_sample(parse_spec("t", {"source": "sklearn", "name": "iris", "title": "I", "rows": 200}), 0)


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

    clean = draw_sample(parse_spec("t", synthetic(rows=400, train_size=200)), 0)[1]
    noisy_spec = parse_spec("t", synthetic(rows=400, train_size=200, label_noise=0.3))
    rows, labels = draw_sample(noisy_spec, 0)
    wrong = sum((r[0] + r[1] > 0) != bool(y) for r, y in zip(rows, labels))
    assert 0.2 < wrong / 400 < 0.4 and labels != clean

    rows, _ = draw_sample(parse_spec("t", synthetic(rows=400, train_size=200, missing=0.25)), 0)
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
    assert list(COMMITTED)[0] == "iris"  # the app opens the first dataset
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
        assert set(s["labels"][:train]) == set(s["labels"][train:]) == set(range(k))
