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
    # export_onnx.py --check: |onnx - torch| <= atol + rtol * max|torch| per float output (float32 drift
    # grows with a tensor's scale); a model whose tests measured more drift declares it here
    check_tolerance: tuple[float, float] = (1e-4, 1e-5)

    @property
    def input_names(self) -> list[str]:
        return list(self.sample_inputs)


class HookCapture:
    """Forward hooks on named nn.Identity hook points. Each hook stores the live output
    tensor, so ONNX tracing records it as a graph output."""

    def __init__(self):
        self.captured: dict[str, torch.Tensor] = {}

    def register(self, module: nn.Module, name: str) -> None:
        def hook(_module, _inputs, output):
            self.captured[name] = output

        module.register_forward_hook(hook)

    def take(self) -> dict[str, torch.Tensor]:
        captured, self.captured = self.captured, {}
        return captured


@dataclass(frozen=True)
class Hook:
    """One graph output taken from a hook point, for exporters that declare their outputs as a table
    (kumo_tabular.HOOKS): `module` is the hook point's path (register it with HookCapture under that
    path), `axes` the output's axis names (structure.py KINDS order; dynamic ones via
    dynamic_axes_from), `permute` reorders the model's layout into those axes (None = as is),
    `reshape` = "heads" turns (batch, [rows,] heads, 1, 1) per-head scalars into (batch, heads),
    "head_channels" turns (batch, [cells,] heads, 1, dim) per-head vectors into (batch, heads, dim)
    (the first cell's: they are the same for every cell)."""

    name: str
    module: str
    axes: tuple[str, ...]
    permute: tuple[int, ...] | None = None
    reshape: str | None = None


def take(captured: torch.Tensor, hook: Hook) -> torch.Tensor:
    """The captured tensor of `hook` in its output layout."""
    t = captured.permute(hook.permute) if hook.permute else captured
    if hook.reshape == "heads":
        t = t[:, :, 0, 0] if t.dim() == 4 else t[:, 0, :, 0, 0]
    elif hook.reshape == "head_channels":
        t = t[:, :, 0, :] if t.dim() == 4 else t[:, 0, :, 0, :]
    return t


def dynamic_axes_from(axes: dict[str, tuple[str, ...]], dynamic: set[str]) -> dict[str, dict[int, str]]:
    """torch.onnx.export's dynamic_axes from each tensor's axis names: the axes named in `dynamic`."""
    return {name: {i: a for i, a in enumerate(names) if a in dynamic} for name, names in axes.items()}
