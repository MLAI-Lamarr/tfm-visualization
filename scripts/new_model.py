"""Scaffold a new model: the trimmed package, the exporter, the reference script and the tests, each
a skeleton with TODOs that point to the worked examples (TabPFN v1 for a post-norm row transformer,
Kumo Tabular for a pre-norm model with cells, tokens and inducing points). Never overwrites a file.
See .claude/skills/add-model/SKILL.md for the whole procedure.

    uv run python scripts/new_model.py my_model --title "My Model" --upstream https://github.com/org/repo
"""
import argparse
import re
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent.parent

FILES = {
    "models/$name/pyproject.toml": '''[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "tfm_$name"
version = "0.1.0"
description = "Trimmed $title inference path with hook points (modified from $upstream)"
license = "TODO: the upstream code license, e.g. Apache-2.0"
license-files = ["LICENSE", "NOTICE"]
requires-python = ">=3.12"
dependencies = ["torch>=2.6"]

[tool.hatch.build.targets.wheel]
packages = ["tfm_$name"]
''',
    "models/$name/LICENSE": '''TODO: replace this file with the upstream code's LICENSE, unchanged.
''',
    "models/$name/NOTICE": '''tfm_$name
${underline}

This package is a trimmed copy of the inference path of $title.

Modified from $upstream (TODO: commit). Licensed under TODO (see LICENSE).

  TODO: the upstream copyright lines, and those of any third-party code the files you port carry.

Changes: TODO, e.g. reduced to the branches the released checkpoint uses; attention computed by hand
to expose per-head maps; the train/test split given as a tensor and applied as a mask; named
nn.Identity hook points added; preprocessing ported to a reference function and an nn.Module.

The checkpoint is not part of this package: TODO (where it is downloaded from, its license).
''',
    "models/$name/tfm_$name/__init__.py": '''# Trimmed $title. Modified from $upstream. See NOTICE.
from .loader import load_model
from .model import Model
from .preprocessing import Preprocessor, preprocess

__all__ = ["Model", "Preprocessor", "load_model", "preprocess"]
''',
    "models/$name/tfm_$name/model.py": '''# Modified from $upstream: TODO (files). TODO (copyright, license). See NOTICE.
"""$title forward pass, trimmed to what the released checkpoint uses.

TODO: one paragraph per block of the forward pass (what it computes, its shapes), what was kept and
dropped, and every difference in form (masks instead of slicing, all rows as queries).

Rules (see .claude/skills/add-model/SKILL.md):
  - module and parameter names match upstream, so load_state_dict(strict=True) works;
  - every intermediate worth showing goes through a named nn.Identity hook point, with its shape in a comment;
  - attention by hand (q kᵀ / √d, softmax, context) so per-head maps are hook points;
  - data-dependent sizes (train/test split, valid columns) are tensors applied as masks;
  - no .expand(), torch.zeros_like() or torch.arange(t.shape[i]) of intermediate tensors: the ONNX
    exporter folds them into the sample's sizes. Broadcast with zeros_shaped() instead.
"""
import torch
from torch import Tensor, nn


def zeros_shaped(t: Tensor, dtype: torch.dtype | None = None) -> Tensor:
    """Zeros with t's shape, computed from t's values (isnan · 0), so the traced graph keeps t's sizes
    dynamic: add them to broadcast a tensor to t's shape."""
    return t.isnan().to(t.dtype if dtype is None else dtype) * 0


def train_row_mask(rows: int, train_size: Tensor, device) -> Tensor:
    """(rows,) bool, True for train rows. From the input's row count, so it stays dynamic."""
    return torch.arange(rows, device=device) < train_size


class Model(nn.Module):
    """TODO: the upstream top-level module (same submodule names). forward(x, y, train_size) on the
    preprocessed input, train rows first; returns the logits of every row."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Identity()  # TODO (rows, batch, d)
        self.output = nn.Identity()  # TODO

    def forward(self, x: Tensor, y: Tensor, train_size: Tensor) -> Tensor:
        raise NotImplementedError("TODO: port the forward pass")
''',
    "models/$name/tfm_$name/loader.py": '''# Modified from $upstream: TODO (the checkpoint loading code). See NOTICE.
"""Download the $title checkpoint, build the trimmed model, load the weights (strict)."""
import hashlib
import urllib.request
from pathlib import Path

import torch

from .model import Model

CHECKPOINT_URL = "TODO"
CHECKPOINT_SHA256 = "TODO: sha256 of the released file (e.g. the Hugging Face LFS oid)"
# State-dict entries that are not part of the inference architecture (a KeyError if they vanish).
IGNORED_KEYS: set[str] = set()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_checkpoint(path: Path, url: str = CHECKPOINT_URL, sha256: str = CHECKPOINT_SHA256) -> Path:
    """Download unless present; keep the download only if its sha256 matches."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        got = sha256_file(tmp)
        if got != sha256:
            tmp.unlink()
            raise RuntimeError(f"{url}: sha256 {got}, expected {sha256}; the download was deleted")
        tmp.rename(path)
    return path


def load_model(path: Path) -> Model:
    state = torch.load(download_checkpoint(path), map_location="cpu", weights_only=True)
    for k in IGNORED_KEYS:
        del state[k]
    model = Model()  # TODO: the released config
    model.load_state_dict(state, strict=True)
    return model.eval()
''',
    "models/$name/tfm_$name/preprocessing.py": '''# Modified from $upstream: TODO (the preprocessing code). See NOTICE.
"""$title's feature preprocessing (TODO: which ensemble member, which augmentations are left out).

preprocess() is the step-by-step reference on one table; Preprocessor is the graph version: a batch,
the split as a tensor, selection by mask + gather (never data-dependent slicing), hook points on
every step.
"""
from torch import Tensor, nn


def preprocess(x: Tensor, train_size: int) -> Tensor:
    """Reference: x (rows, features) raw, train rows first -> the model input."""
    raise NotImplementedError("TODO")


class Preprocessor(nn.Module):
    def __init__(self):
        super().__init__()
        self.output = nn.Identity()  # TODO (rows, batch, features)

    def forward(self, x: Tensor, train_size: Tensor) -> Tensor:
        raise NotImplementedError("TODO")
''',
    "tfm_viz/exporters/$name.py": '''"""$title exporter: raw features -> preprocessing -> the trimmed model with hooks -> probes / logit lens
-> readout, in one ONNX graph. Outputs are declared once in HOOKS (name, hook point, axes, layout);
the structure spec names them. Measure the outputs per run first (scripts/output_size.py) and export
only what the page shows."""
import torch
from torch import nn

from tfm_$name import Preprocessor, load_model

from tfm_viz import WEIGHTS_DIR
from tfm_viz.data import sample_task
from tfm_viz.explanations import explain
from tfm_viz.exporters.base import ExportSpec, Hook, HookCapture, dynamic_axes_from, take
from tfm_viz.exporters.readout import READOUT_SUFFIXES, readouts
from tfm_viz.structure import MAX_FEATURES, SECTION_INPUT, attention_stages, stage

CHECKPOINT = WEIGHTS_DIR / "$name" / "TODO.ckpt"
NUM_LAYERS = 0  # TODO
NUM_HEADS = 0  # TODO
MAX_CLASSES = 10
SOFTMAX_TEMPERATURE = 1.0  # TODO: upstream's

ROWS = ("rows", "batch", "dim")
HEADS = ("batch", "heads", "rows", "dim")
ATTENTION = ("batch", "heads", "rows", "rows")
# TODO: one Hook per output, e.g. Hook(f"layer_{l}_attn_q", f"layers.{l}.attn_q", HEADS),
# with permute=... when the model's layout differs from the axes (rows first for per-row tensors)
HOOKS: list[Hook] = []
READOUT_AXES = {"logits": ("rows", "batch", "classes"), "probs": ("rows", "batch", "classes"),
                "pred": ("rows", "batch"), "accuracy": ("batch",)}
PROBES: list[str] = []  # TODO: f"layer_{l}_probe" per layer with a probe / logit lens
OUTPUT_AXES = {
    **{h.name: h.axes for h in HOOKS},
    **{f"{p}_{s}": READOUT_AXES[s] for p in PROBES for s in ("logits", *READOUT_SUFFIXES)},
    "final_logits": READOUT_AXES["logits"], **{f"final_{s}": READOUT_AXES[s] for s in READOUT_SUFFIXES},
}
OUTPUT_NAMES = list(OUTPUT_AXES)
DYNAMIC = {"rows", "batch", "features"}


class Graph(nn.Module):
    """The exported graph: x (rows, batch, F), y (rows, batch), train_size, num_classes -> OUTPUT_NAMES."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.preprocessor = Preprocessor()
        self.hooks = HookCapture()
        modules = dict(model.named_modules()) | {f"preprocessor.{n}": m for n, m in self.preprocessor.named_modules()}
        for hook in HOOKS:
            self.hooks.register(modules[hook.module], hook.module)

    def forward(self, x, y, train_size, num_classes):
        logits = self.model(self.preprocessor(x, train_size), y, train_size)  # TODO: layouts
        captured = self.hooks.take()
        outputs = {h.name: take(captured[h.module], h) for h in HOOKS}
        outputs["final_logits"] = logits
        # TODO: outputs[f"{probe}_logits"] for every probe (trained probes or the model's own head)
        readouts(outputs, [*PROBES, "final"], y, train_size, num_classes, SOFTMAX_TEMPERATURE)
        return tuple(outputs[name] for name in OUTPUT_NAMES)


def sample_inputs(rows: int = 60, train_size: int = 50, batch: int = 1, seed: int = 0,
                  dataset: str = "iris") -> dict[str, torch.Tensor]:
    x_raw, y = sample_task(dataset, rows, batch, seed)
    return {"x": torch.from_numpy(x_raw), "y": torch.from_numpy(y),
            "train_size": torch.tensor(train_size, dtype=torch.int64),
            "num_classes": torch.tensor(int(y.max()) + 1, dtype=torch.int64)}


def structure() -> dict:
    """TODO: what the graph computes (tfm_viz/structure.py): sections in forward-pass order, each stage
    with its kind and inputs; breakdowns for the steps a stage hides. Examples: tabpfn_v1.structure()
    (post-norm, add_norm), kumo_tabular.structure() (pre-norm residual_add, cells, tokens)."""
    return {
        "inputs": {"x": "features", "y": "labels", "train_size": "train_size", "num_classes": "num_classes"},
        "limits": {"max_features": MAX_FEATURES, "max_classes": MAX_CLASSES},
        "final": {"probs": "final_probs", "pred": "final_pred", "accuracy": "final_accuracy"},
        # "logit_lens": {"section": "layer", "source": "trained" or "final_head",
        #                "probs": "layer_{layer}_probe_probs", "accuracy": "layer_{layer}_probe_accuracy"},
        # modules (MODULES): input -> compression (optional: a block that turns a row's cells into one
        # vector before the ICL layers) -> icl -> output; per-layer sections are titled "<name> layer"
        "modules": {"input": {"description": "TODO"}, "icl": {"description": "TODO"},
                    "output": {"description": "TODO"}},
        "sections": [
            {"id": "embedding", "title": "Embedding", "role": "embedding", "module": "input", "per_layer": False,
             "stages": [stage("embedding", "Embedding", "embedding", "row_vectors", "TODO",
                              inputs={"from": SECTION_INPUT})]},  # TODO: preprocessing section before it
            {"id": "layer", "title": "ICL layer", "role": "layer", "module": "icl", "per_layer": True,
             "layers": {"count": NUM_LAYERS, "heads": NUM_HEADS},
             "stages": [*attention_stages("layer_{layer}_attn")]},  # TODO: the rest of the layer
            {"id": "final", "title": "Prediction", "role": "prediction", "module": "output", "per_layer": False, "stages": [
                stage("final", "Prediction", "final_probs", "class_probs", "TODO", inputs={"from": SECTION_INPUT}),
            ]},
        ],
    }


def build() -> ExportSpec:
    module = Graph(load_model(CHECKPOINT)).eval()
    axes = {"x": ("rows", "batch", "features"), "y": ("rows", "batch"), **OUTPUT_AXES}
    return ExportSpec(
        name="$name",
        module=module,
        sample_inputs=sample_inputs(),
        output_names=OUTPUT_NAMES,
        dynamic_axes=dynamic_axes_from(axes, DYNAMIC),
        metadata={"title": "$title", "softmax_temperature": SOFTMAX_TEMPERATURE, "output_axes": OUTPUT_AXES,
                  # the guided tour's texts: add the model to tfm_viz/explanations.py (SUMMARIES, TEXTS)
                  "structure": explain(structure(), "$name"), "notes": {}},
    )
''',
    "scripts/make_reference_$name.py": '''"""Write tests/fixtures/${name}_reference.npz from the upstream $title code ($upstream, pinned in
pyproject.toml's `reference` dependency group).

    uv run python scripts/make_reference_$name.py

Upstream runs unmodified through its public API, with these runtime additions: TODO (e.g. a recipe
without random augmentations, the weights loaded from weights/$name/, attention wrapped to record
per-head maps, forward hooks that clone module outputs: inference paths often write in place).
Keys: "<run>__<name>"; TODO: list them with their layouts. Keep the file small (a few MB to ~20):
store per-head tensors only for the first layer, the residual stream for every layer.
"""
import numpy as np
import torch

from tfm_viz import FIXTURES_DIR
from tfm_viz.data import sample_task

# name -> (dataset, rows, train_size, batch, seed); include missing values and a dropped feature
TASKS = {
    "iris": ("iris", 40, 25, 1, 0),
    "wine": ("wine", 30, 18, 1, 1),
}


def main() -> None:
    torch.manual_seed(0)
    fixture = {}
    for run, (dataset, rows, train_size, batch, seed) in TASKS.items():
        x_raw, y = sample_task(dataset, rows, batch, seed)
        raise NotImplementedError("TODO: run upstream, record the intermediates")
    path = FIXTURES_DIR / "${name}_reference.npz"
    np.savez_compressed(path, runs=np.array(list(TASKS)), **fixture)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
''',
    "tests/test_$name.py": '''"""Parity tests for the trimmed $title against tests/fixtures/${name}_reference.npz
(scripts/make_reference_$name.py, from the upstream code). Mirrors tests/test_kumo_tabular.py:
checkpoint (sha256, strict load), preprocessing (reference and graph module), every hooked stage
against the fixture, the hook chain, the graph from raw features with its readout, and ONNX against
torch at row, feature and batch counts other than the sample's."""
import pytest

pytestmark = pytest.mark.skip("scaffold: write the tests (remove this line)")

import onnx_parity  # noqa: E402

ATOL = 1e-4


def test_checkpoint_loads_strict():
    """TODO"""


def test_preprocessing():
    """TODO"""


def test_layer_outputs():
    """TODO: atol 1e-4 for logits / probabilities / attention maps; 1e-4 + 1e-5·max|t| for a growing
    residual stream"""


def test_onnx_matches_torch():
    """TODO: onnx_parity.onnx_session(build(), tmp) and onnx_parity.assert_onnx_matches_torch(...) on
    feature counts other than the sample's (the exporter may have folded the sample's sizes in)"""
''',
}

NEXT_STEPS = """
Wrote the skeleton of {name}. Next (the add-model skill has the details):
  1. models/{name}/LICENSE: the upstream LICENSE; NOTICE and pyproject.toml license: fill in.
  2. pyproject.toml: "tfm_{name}" in [project] dependencies and [tool.uv.sources] tfm_{name} = {{ workspace = true }};
     the upstream package in the `reference` dependency group, pinned; then `uv sync`.
  3. scripts/download_weights.py CHECKPOINTS: add "{name}".
  4. Port the model (strict load first), the preprocessing, the reference script; make the tests pass.
  5. tfm_viz/exporters/__init__.py REGISTRY: add {name} once the exporter builds; then
     uv run python scripts/output_size.py --model {name} --rows 100 --features <max>
     uv run python scripts/export_onnx.py --model {name} --check
"""


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="the model key, e.g. tabicl_v2 (lowercase, underscores)")
    parser.add_argument("--title", required=True, help='shown in the model picker, e.g. "TabICL v2"')
    parser.add_argument("--upstream", required=True, help="the upstream repository URL")
    parser.add_argument("--root", type=Path, default=ROOT, help="where to write (tests use a temporary one)")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z][a-z0-9_]*", args.name):
        raise SystemExit(f"{args.name!r}: use lowercase letters, digits and underscores")

    values = {"name": args.name, "title": args.title, "upstream": args.upstream,
              "underline": "=" * len(f"tfm_{args.name}")}
    files = {args.root / Template(path).substitute(values): Template(text).substitute(values)
             for path, text in FILES.items()}
    if existing := [str(p) for p in files if p.exists()]:
        raise SystemExit("would overwrite: " + ", ".join(existing))
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path.relative_to(args.root)}")
    print(NEXT_STEPS.format(name=args.name))
    return list(files)


if __name__ == "__main__":
    main()
