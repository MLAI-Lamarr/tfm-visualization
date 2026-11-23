"""Parity tests for the trimmed TabICLv2 against tests/fixtures/tabicl_v2_reference.npz
(scripts/make_reference_tabicl_v2.py, from the upstream code). Mirrors tests/test_kumo_tabular.py:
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
