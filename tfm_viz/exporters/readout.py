"""Readouts shared by the exporters, inside the graph so consumers do no math: classification (logits ->
probabilities, predicted class, accuracy) and quantile regression (quantiles -> mean, median, interval,
R², RMSE in target units)."""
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


# --- regression -----------------------------------------------------------------------------------
# A quantile regressor's raw output is Q quantiles per row at the levels α_i = (i + 1) / (Q + 1), in the
# model's (standardized) target units. The readout sorts them (upstream's fix for crossing quantiles),
# maps them back to target units and summarizes them; all inside the graph.

REGRESSION_SUFFIXES = ("quantiles", "mean", "median", "lower", "upper", "r2", "rmse")
INTERVAL = (0.1, 0.9)  # lower / upper quantile levels


def quantile_index(level: float, num_quantiles: int) -> int:
    """The quantile at `level` on the grid α_i = (i + 1) / (Q + 1) (upstream's spline passes through it)."""
    index = round(level * (num_quantiles + 1)) - 1
    assert abs((index + 1) / (num_quantiles + 1) - level) < 1e-9, f"level {level} is not on the grid"
    return index


def test_r2_rmse(pred: Tensor, y: Tensor, train_size: Tensor) -> tuple[Tensor, Tensor]:
    """(batch,) R² (sklearn's r2_score: 1 − SSE / SST around the test targets' mean) and RMSE over the
    test rows with a known (finite) target. NaN without such rows; R² is NaN when SST is 0."""
    is_test = torch.arange(y.shape[0], device=y.device)[:, None] >= train_size
    known = is_test & y.isfinite()
    count = known.sum(dim=0).float()
    y0 = torch.where(known, y, 0.0)
    err = torch.where(known, (pred - y0).square(), 0.0).sum(dim=0)
    mean = y0.sum(dim=0) / count
    sst = torch.where(known, (y0 - mean).square(), 0.0).sum(dim=0)
    r2 = torch.where(sst > 0, 1 - err / sst, torch.nan)
    return r2, (err / count).sqrt()


def regression_readout(prefix: str, raw: Tensor, y: Tensor, train_size: Tensor, mean: Tensor, scale: Tensor,
                       num_quantiles: int) -> dict[str, Tensor]:
    """raw (rows, batch, Q) quantiles in standardized units (Q = num_quantiles, the model's constant); y
    (rows, batch) targets (NaN = unknown); mean / scale (batch,) of the train targets. -> {prefix}_quantiles (rows, batch, Q) ascending in
    target units, _mean / _median / _lower / _upper (rows, batch), _r2 / _rmse (batch,)."""
    q = raw.sort(dim=-1).values * scale[:, None] + mean[:, None]
    n = num_quantiles
    pred = q.mean(dim=-1)
    r2, rmse = test_r2_rmse(pred, y, train_size)
    return {f"{prefix}_quantiles": q, f"{prefix}_mean": pred, f"{prefix}_median": q[..., quantile_index(0.5, n)],
            f"{prefix}_lower": q[..., quantile_index(INTERVAL[0], n)],
            f"{prefix}_upper": q[..., quantile_index(INTERVAL[1], n)], f"{prefix}_r2": r2, f"{prefix}_rmse": rmse}
