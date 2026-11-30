"""Export a registered model to exports/<model>/{<model>.onnx, manifest.json, sample.npz}.

    uv run python scripts/export_onnx.py --model tabpfn_v1 --check
"""
import argparse
import json

import numpy as np
import onnx
import torch

from tfm_viz import EXPORTS_DIR
from tfm_viz.exporters import REGISTRY
from tfm_viz.structure import validate_explanations, validate_structure

OPSET = 17


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(REGISTRY))
    parser.add_argument("--check", action="store_true", help="compare onnxruntime against torch on the sample")
    args = parser.parse_args()

    spec = REGISTRY[args.model].build()
    out_dir = EXPORTS_DIR / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{spec.name}.onnx"
    inputs = tuple(spec.sample_inputs.values())

    with torch.no_grad():
        torch_outputs = [t.numpy() for t in spec.module(*inputs)]
        torch.onnx.export(
            spec.module, inputs, onnx_path,
            input_names=spec.input_names, output_names=spec.output_names,
            dynamic_axes=spec.dynamic_axes, opset_version=OPSET, dynamo=False,
        )
    onnx.checker.check_model(str(onnx_path))

    def describe(name, array):
        return {"name": name, "dtype": str(array.dtype), "sample_shape": list(array.shape)}

    sample_inputs = {k: v.numpy() for k, v in spec.sample_inputs.items()}
    if "structure" in spec.metadata:
        ranks = {name: a.ndim for name, a in zip(spec.output_names, torch_outputs)}
        structure = spec.metadata["structure"]
        if errors := validate_structure(structure, spec.input_names, ranks) + validate_explanations(structure):
            raise SystemExit("invalid structure spec:\n  " + "\n  ".join(errors))
    manifest = {
        "model": spec.name,
        "onnx": onnx_path.name,
        "opset": OPSET,
        "inputs": [describe(k, v) for k, v in sample_inputs.items()],
        "outputs": [describe(k, v) for k, v in zip(spec.output_names, torch_outputs)],
        "dynamic_axes": spec.dynamic_axes,
        **spec.metadata,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    np.savez(out_dir / "sample.npz", **sample_inputs, **dict(zip(spec.output_names, torch_outputs)))
    print(f"wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.0f} MB), manifest.json, sample.npz")

    if args.check:
        import onnxruntime as ort

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_outputs = session.run(spec.output_names, sample_inputs)
        # float32 drift grows with the tensor's scale, so the tolerance is atol + rtol * max|tensor|
        # (spec.check_tolerance, default 1e-4 + 1e-5 * max|tensor|). Bool and integer outputs (masks,
        # predicted classes) must match exactly.
        atol, rtol = spec.check_tolerance

        def error(a, b):
            if b.dtype.kind in "bi":
                return float("inf") if np.any(a != b) else 0.0
            return float(np.nanmax(np.abs(a - b), initial=0) / (atol + rtol * np.nanmax(np.abs(b), initial=0)))

        worst = max((error(a, b), name) for name, a, b in zip(spec.output_names, ort_outputs, torch_outputs))
        print(f"worst |onnx - torch| / tolerance over {len(ort_outputs)} outputs: {worst[0]:.2f} ({worst[1]})")
        if worst[0] > 1:
            raise SystemExit(f"ONNX output {worst[1]} differs from torch by more than the tolerance")


if __name__ == "__main__":
    main()
