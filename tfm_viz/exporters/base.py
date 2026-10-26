from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class ExportSpec:
    """Everything scripts/export_onnx.py needs to export one model."""

    name: str
    module: nn.Module  # forward(*inputs) -> tuple of outputs, in output_names order
    sample_inputs: dict[str, torch.Tensor]  # in forward-argument order
    output_names: list[str]
    dynamic_axes: dict[str, dict[int, str]]
    metadata: dict = field(default_factory=dict)  # copied into manifest.json

    @property
    def input_names(self) -> list[str]:
        return list(self.sample_inputs)
