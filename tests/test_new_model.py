"""scripts/new_model.py writes a skeleton that compiles, parses and never overwrites."""
import importlib.util
import py_compile
import tomllib

import pytest

from tfm_viz import ROOT


def load_scaffold():
    spec = importlib.util.spec_from_file_location("new_model", ROOT / "scripts" / "new_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scaffold_writes_a_compiling_skeleton(tmp_path):
    scaffold = load_scaffold()
    args = ["demo_model", "--title", "Demo Model", "--upstream", "https://example.org/demo", "--root", str(tmp_path)]
    files = scaffold.main(args)
    names = {p.relative_to(tmp_path).as_posix() for p in files}
    assert {"models/demo_model/tfm_demo_model/model.py", "tfm_viz/exporters/demo_model.py",
            "scripts/make_reference_demo_model.py", "tests/test_demo_model.py"} <= names
    for path in files:
        if path.suffix == ".py":
            py_compile.compile(str(path), doraise=True)
        assert "$" not in path.read_text(), f"{path}: unfilled template"
    project = tomllib.loads((tmp_path / "models/demo_model/pyproject.toml").read_text())["project"]
    assert project["name"] == "tfm_demo_model"
    with pytest.raises(SystemExit, match="would overwrite"):
        scaffold.main(args)


def test_scaffold_rejects_bad_names(tmp_path):
    with pytest.raises(SystemExit, match="lowercase"):
        load_scaffold().main(["Demo-Model", "--title", "D", "--upstream", "u", "--root", str(tmp_path)])
