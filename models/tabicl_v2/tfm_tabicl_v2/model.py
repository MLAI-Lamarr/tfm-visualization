# Modified from https://github.com/soda-inria/tabicl: TODO (files). TODO (copyright, license). See NOTICE.
"""TabICLv2 forward pass, trimmed to what the released checkpoint uses.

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
