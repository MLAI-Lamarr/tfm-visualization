# Modified from https://github.com/soda-inria/tabicl: TODO (the preprocessing code). See NOTICE.
"""TabICLv2's feature preprocessing (TODO: which ensemble member, which augmentations are left out).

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
