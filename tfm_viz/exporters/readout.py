"""Classification readout shared by the exporters: logits -> probabilities, predicted class and
accuracy, inside the graph, so consumers do no math."""
import torch
from torch import Tensor

READOUT_SUFFIXES = ("probs", "pred", "accuracy")


def class_probs(logits: Tensor, num_classes: Tensor, temperature: float) -> Tensor:
    """(rows, batch, C) logits -> softmax over the first num_classes logits divided by temperature.
    Classes >= num_classes get probability 0."""
    keep = torch.arange(logits.shape[-1], device=logits.device) < num_classes
    return (logits / temperature).masked_fill(~keep, -torch.inf).softmax(dim=-1)


def test_accuracy(pred: Tensor, y: Tensor, train_size: Tensor) -> Tensor:
    """(batch,) accuracy over the test rows (rows >= train_size) whose label y is >= 0.
    NaN when no test row has a label."""
    is_test = torch.arange(y.shape[0], device=y.device)[:, None] >= train_size
    labelled = is_test & (y >= 0)
    correct = labelled & (pred == y.long())
    return correct.sum(dim=0).float() / labelled.sum(dim=0).float()


def readouts(outputs: dict[str, Tensor], prefixes: list[str], y: Tensor, train_size: Tensor, num_classes: Tensor,
             temperature: float) -> None:
    """readout() of every `<prefix>_logits` in `outputs` (the probes, then "final"), added to `outputs`."""
    for prefix in prefixes:
        outputs.update(readout(prefix, outputs[f"{prefix}_logits"], y, train_size, num_classes, temperature))


def readout(prefix: str, logits: Tensor, y: Tensor, train_size: Tensor, num_classes: Tensor,
            temperature: float) -> dict[str, Tensor]:
    """{prefix}_probs (rows, batch, C), {prefix}_pred (rows, batch) int64, {prefix}_accuracy (batch,)."""
    probs = class_probs(logits, num_classes, temperature)
    pred = probs.argmax(dim=-1)
    return {f"{prefix}_probs": probs, f"{prefix}_pred": pred,
            f"{prefix}_accuracy": test_accuracy(pred, y, train_size)}
