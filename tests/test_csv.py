"""CSV datasets: the shared reader cases (tests/fixtures/csv_cases.json, also run by the
TypeScript reader), csv specs (defaults, bare CSV files, errors) and the golden samples the
TypeScript sampler is compared with."""
import json
import math

import pytest

from tfm_viz import FIXTURES_DIR, ROOT
from tfm_viz.datasets import catalog, draw_sample, parse_spec
from tfm_viz.datasets.csvfile import CsvError, detect_separator, read_table
from tfm_viz.datasets.errors import SpecError

CASES = json.loads((FIXTURES_DIR / "csv_cases.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_shared_case(case):
    text = case["text"]
    expect = case["expect"]
    if "error" in expect:
        with pytest.raises(CsvError) as info:
            read_table(text, case.get("target"), case.get("exclude", []), case.get("task", "classification"))
        error = dict(expect["error"])
        assert info.value.code == error.pop("code"), str(info.value)
        assert {k: info.value.params.get(k) for k in error} == error, str(info.value)
        return
    table = read_table(text, case.get("target"), case.get("exclude", []), case.get("task", "classification"))
    assert table.feature_names == expect["feature_names"]
    assert table.class_names == expect["class_names"]
    assert [[None if math.isnan(v) else v for v in row] for row in table.features.tolist()] == expect["features"]
    assert table.labels.tolist() == expect["labels"]
    assert table.dropped == expect["dropped"]


def test_separator_detection():
    assert detect_separator("a;b;c\n1,2;3") == ";"
    assert detect_separator('"a;b",c\n') == ","
    assert detect_separator("a\tb\n") == "\t"
    assert detect_separator("single\n") == ","


def test_comma_decimal_hint():
    with pytest.raises(CsvError, match="dot as the decimal separator"):
        read_table("x;y;class\n1,5;2;a\n2,5;3;b\n")


def csv_spec(text: str, **raw):
    return parse_spec("t", {"source": "csv", "file": "t.csv"} | raw, lambda _: text)


def rows_csv(n: int, k: int = 2) -> str:
    return "x,y\n" + "".join(f"{i},c{i % k}\n" for i in range(n))


def test_csv_sizes():
    spec = csv_spec(rows_csv(300))
    assert (spec.rows, spec.train_size, spec.title) == (60, 50, "t")
    spec = csv_spec(rows_csv(30))
    assert (spec.rows, spec.train_size) == (30, 20)
    spec = csv_spec(rows_csv(25, k=10))  # the test side needs max(10, classes) rows
    assert (spec.rows, spec.train_size) == (25, 15)


def test_csv_size_errors():
    with pytest.raises(CsvError) as info:
        csv_spec(rows_csv(11))  # 2 classes need 2 + 10 rows
    assert info.value.code == "too_few_rows" and info.value.params == {"rows": 11}
    assert csv_spec(rows_csv(11), rows=11, train_size=8).train_size == 8
    assert csv_spec(rows_csv(12)).train_size == 2
    with pytest.raises(SpecError, match="only 30 rows"):
        csv_spec(rows_csv(30), rows=40, train_size=30)
    with pytest.raises(SpecError, match="'file' must be"):
        parse_spec("t", {"source": "csv", "file": "../x.csv"}, lambda _: "")
    with pytest.raises(SpecError, match="'exclude' must be"):
        csv_spec(rows_csv(30), exclude="x")


def test_bare_csv_and_specs_in_a_folder(tmp_path):
    repo, local = tmp_path / "repo", tmp_path / "local"
    repo.mkdir()
    local.mkdir()
    (repo / "data.csv").write_text(rows_csv(100, 3).replace("x,y", "a,b"))
    (repo / "data.json").write_text(json.dumps({"source": "csv", "file": "data.csv", "title": "Data", "rows": 30,
                                                "train_size": 20}))
    (repo / "raw.csv").write_text(rows_csv(50))
    (repo / "other.csv").write_text(rows_csv(80))
    (repo / "uses_other.json").write_text(json.dumps({"source": "csv", "file": "other.csv"}))
    (local / "mine.csv").write_text(rows_csv(40))
    (local / "texty.csv").write_text("x,island,y\n1,a,b\n")
    specs, warnings = catalog(specs_dir=repo, local_dir=local)
    assert sorted(specs) == ["data", "mine", "raw", "uses_other"]  # other.csv belongs to uses_other.json
    assert specs["data"].rows == 30 and specs["raw"].title == "raw" and specs["uses_other"].title == "other"
    assert len(warnings) == 1 and "texty.csv" in warnings[0] and "island" in warnings[0]


def test_python_draws_the_golden_samples():
    golden = json.loads((FIXTURES_DIR / "datasets_golden.json").read_text())
    text = (ROOT / golden["csv"]).read_text(encoding="utf-8")
    for case in golden["cases"]:
        spec = parse_spec(case["name"], case["spec"], lambda _: text)
        assert (spec.rows, spec.train_size, spec.class_names) == (case["rows"], case["train_size"], case["class_names"])
        for sample in case["samples"]:
            rows, labels = draw_sample(spec, sample["seed"])
            assert [[None if math.isnan(v) else v for v in r] for r in rows] == sample["rows"], case["name"]
            assert labels == sample["labels"], case["name"]


def target_csv(n: int) -> str:
    return "x,y\n" + "".join(f"{i},{i * 0.5}\n" for i in range(n))


def test_csv_regression_sizes():
    """Regression: rows default to min(60, usable rows), train_size to rows - 10; no class rules."""
    spec = csv_spec(target_csv(300), task="regression")
    assert (spec.rows, spec.train_size, spec.class_names, spec.task) == (60, 50, [], "regression")
    assert csv_spec(target_csv(12), task="regression").train_size == 2
    with pytest.raises(CsvError) as info:
        csv_spec(target_csv(11), task="regression")
    assert info.value.code == "too_few_rows" and "need at least 12" in str(info.value)
    with pytest.raises(CsvError) as info:
        csv_spec(rows_csv(30), task="regression")  # text target
    assert info.value.code == "text_in_target"
    rows, targets = draw_sample(csv_spec(target_csv(300), task="regression"), 0)
    assert all(t == r[0] * 0.5 for r, t in zip(rows, targets))
