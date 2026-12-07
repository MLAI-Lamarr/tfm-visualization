"""Where each published model comes from and under which licenses (the web app's "Models & licenses").

The public site serves ONNX files converted from the original checkpoints, so every model names its code
and weights sources and licenses, and `scripts/publish_web.py` ships the license files of its package
(`models/<package>/`) next to its chunks. A new model adds its entry here (`tests/test_credits.py`).
"""
from tfm_viz import ROOT

MODELS_DIR = ROOT / "models"

# license files copied from models/<package>/ next to the model's chunks, when present
LICENSE_FILES = ("LICENSE", "NOTICE", "WEIGHTS_LICENSE")


def _source(label: str, url: str, license: str) -> dict:
    return {"label": label, "url": url, "license": license}


PACKAGES = {
    "tabpfn_v1": {
        "copyright": "Copyright 2022 The University of Freiburg "
                     "(Noah Hollmann, Samuel Müller, Katharina Eggensperger, Frank Hutter)",
        "code": _source("automl/TabPFN (tabpfn_v1 branch)", "https://github.com/automl/TabPFN/tree/tabpfn_v1",
                        "Apache-2.0"),
        "weights": _source("automl/TabPFN (tabpfn_v1 branch)", "https://github.com/automl/TabPFN/tree/tabpfn_v1",
                           "Apache-2.0"),
    },
    "kumo_tabular": {
        "copyright": "Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES",
        "code": _source("NVIDIA/structured-data-models", "https://github.com/NVIDIA/structured-data-models",
                        "Apache-2.0"),
        "weights": _source("nvidia/Kumo-Tabular v1.0.1 (small)", "https://huggingface.co/nvidia/Kumo-Tabular",
                           "OpenMDW-1.1"),
    },
    "tabicl_v2": {
        "copyright": "Copyright (c) 2025, Soda team @ Inria",
        "code": _source("soda-inria/tabicl 2.2.0", "https://github.com/soda-inria/tabicl", "BSD-3-Clause"),
        "weights": _source("jingang/TabICL", "https://huggingface.co/jingang/TabICL", "BSD-3-Clause"),
    },
}

# web model name (tfm_viz.exporters.REGISTRY) -> package under models/
MODEL_PACKAGES = {
    "tabpfn_v1": "tabpfn_v1",
    "kumo_tabular": "kumo_tabular",
    "tabicl_v2_classifier": "tabicl_v2",
    "tabicl_v2_regressor": "tabicl_v2",
}


def license_files(model: str) -> list:
    """The license files of the model's package, in LICENSE_FILES order."""
    package = MODELS_DIR / MODEL_PACKAGES[model]
    return [package / name for name in LICENSE_FILES if (package / name).exists()]


def credits(model: str) -> dict:
    """index.json's `credits` of a model: copyright, code and weights sources, the license files' names."""
    return {**PACKAGES[MODEL_PACKAGES[model]], "files": [path.name for path in license_files(model)]}
