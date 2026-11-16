"""Shared by the per-model tests: export a model's graph to a temporary ONNX file and compare
onnxruntime with torch on given inputs."""
import numpy as np
import pytest
import torch

from tfm_viz.exporters.base import ExportSpec

OPSET = 17  # scripts/export_onnx.py


def onnx_session(spec: ExportSpec, directory):
    """An onnxruntime session of `spec`'s graph, exported like scripts/export_onnx.py does."""
    ort = pytest.importorskip("onnxruntime")
    path = directory / f"{spec.name}.onnx"
    with torch.no_grad():
        torch.onnx.export(spec.module, tuple(spec.sample_inputs.values()), path,
                          input_names=spec.input_names, output_names=spec.output_names,
                          dynamic_axes=spec.dynamic_axes, opset_version=OPSET, dynamo=False)
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def assert_onnx_matches_torch(session, graph: torch.nn.Module, output_names: list[str],
                              inputs: dict[str, torch.Tensor], atol: float, rtol: float,
                              probs_atol: float | None = None) -> None:
    """Every output: same shape; bool / int outputs equal; float outputs within atol + rtol·max|torch|
    (float32 drift grows with a tensor's scale; NaN only where torch has NaN); `*_probs` outputs
    also within `probs_atol` if given."""
    with torch.no_grad():
        expected = [t.numpy() for t in graph(*inputs.values())]
    got = session.run(list(output_names), {k: v.numpy() for k, v in inputs.items()})
    for name, a, b in zip(output_names, got, expected):
        assert a.shape == b.shape, name
        if a.dtype.kind in "bi":
            np.testing.assert_array_equal(a, b, err_msg=name)
            continue
        if probs_atol is not None and name.endswith("_probs"):
            np.testing.assert_allclose(a, b, atol=probs_atol, rtol=0, err_msg=name)
        np.testing.assert_allclose(a, b, atol=atol + rtol * np.nanmax(np.abs(b), initial=0), rtol=0, err_msg=name)
