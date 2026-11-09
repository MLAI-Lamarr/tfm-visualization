# Modified from NVIDIA/structured-data-models (commit 30564cd): sdm/models/kumo/tabular/recipe.py and
# sdm/processing/numerical/{constant.py, standardize.py, clip.py, sigma_clip.py}.
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. Licensed under the Apache License, Version 2.0.
# See NOTICE.
"""Kumo Tabular's feature preprocessing for one ensemble member without augmentation.

Upstream's default recipe, numerical features, ensemble member 0:
    Cast(float64) -> DropConstantColumns -> Standardize(eps=1e-6) -> Clip(-100, 100)
    -> Choice(round_robin): member 0 = Identity -> ClipSigma(4, log) -> FlipSign
    -> ShuffleColumns(latin) -> SelectColumns(500) -> Cast(float32)
FlipSign, ShuffleColumns (and ShuffleCategories on the target) are random ensemble
augmentations and are left out here; SelectColumns(500) never applies (at most 100 features).
Every statistic is fitted on the train rows only and applied to all rows; NaN stays NaN
(the model imputes it).

`preprocess()` is the step-by-step reference in float64 on one table. `Preprocessor` is the
graph version: float32, a batch of tables, the split as a tensor, and dropped columns removed by
a gather that moves the kept columns to the front (the rest is 0 and `num_columns` says how many
are valid), so no shape depends on the data.
"""
import torch
from torch import Tensor, nn

CLIP = 100.0
STANDARDIZE_EPS = 1e-6
SIGMA_THRESHOLD = 4.0


def keep_columns(train: Tensor) -> Tensor:
    """(F,) or (batch, F) bool: DropConstantColumns keeps a column if some train value differs
    from the first train row's (NaN differs from everything) and not all train values are NaN.
    With at most one train row every column is kept. train: (..., rows, F)."""
    if train.shape[-2] <= 1:
        return torch.ones(train.shape[:-2] + train.shape[-1:], dtype=torch.bool, device=train.device)
    different = (train != train[..., :1, :]).any(dim=-2)
    return different & ~train.isnan().all(dim=-2)


def sigma_bounds(train: Tensor) -> tuple[Tensor, Tensor]:
    """ClipSigma's fit on (..., rows, F) train values: mean ± 4 std of the values within the first
    mean ± 4 std (sample std, at least 1e-6); NaN/inf are ignored."""
    finite = train.isfinite()
    count = finite.sum(dim=-2, keepdim=True)
    mean = torch.where(finite, train, 0.0).sum(dim=-2, keepdim=True) / count
    mean = torch.where(count > 0, mean, 0.0)
    var = torch.where(finite, (train - mean).square(), 0.0).sum(dim=-2, keepdim=True) / (count - 1).clamp(min=1)
    std = var.sqrt().clamp(min=1e-6)
    keep = finite & (train >= mean - SIGMA_THRESHOLD * std) & (train <= mean + SIGMA_THRESHOLD * std)
    kept = keep.sum(dim=-2, keepdim=True)
    kept_mean = torch.where(keep, train, 0.0).sum(dim=-2, keepdim=True) / kept.clamp(min=1)
    kept_var = torch.where(keep, train - kept_mean, 0.0).square().sum(dim=-2, keepdim=True) / (kept - 1).clamp(min=1)
    kept_std = kept_var.sqrt().clamp(min=1e-6)
    mean = torch.where(kept > 0, kept_mean, mean)
    std = torch.where(kept > 0, kept_std, std)
    return mean - SIGMA_THRESHOLD * std, mean + SIGMA_THRESHOLD * std


def log_clip(x: Tensor, lower: Tensor, upper: Tensor) -> Tensor:
    """ClipSigma(method="log"): the bounds widen by log1p(|x|) before clamping; NaN stays NaN."""
    log_abs = x.abs().log1p()
    return torch.minimum(log_abs + upper, torch.maximum(lower - log_abs, x))


def standardize_stats(train: Tensor) -> tuple[Tensor, Tensor]:
    """Standardize(eps=1e-6) fit: mean and population std + eps over the finite train values."""
    finite = train.isfinite()
    count = finite.sum(dim=-2, keepdim=True)
    mean = torch.where(finite, train, 0.0).sum(dim=-2, keepdim=True) / count
    mean = torch.where(mean.isnan(), 0.0, mean)
    var = torch.where(finite, (train - mean).square(), 0.0).sum(dim=-2, keepdim=True) / count
    var = torch.where(var.isnan(), 0.0, var)
    return mean, var.sqrt() + STANDARDIZE_EPS


def preprocess(x: Tensor, train_size: int) -> Tensor:
    """Reference: x (rows, F) raw features, train rows first -> (rows, F_kept) float32."""
    x = x.to(torch.float64)
    x = x[:, keep_columns(x[:train_size])]
    mean, scale = standardize_stats(x[:train_size])
    x = ((x - mean) / scale).clamp(-CLIP, CLIP)
    lower, upper = sigma_bounds(x[:train_size])
    return log_clip(x, lower, upper).to(torch.float32)


def kept_index(keep: Tensor) -> Tensor:
    """(batch, F) bool -> (batch, F) int64: the original index of the j-th kept column, F where
    there is none. The j-th kept column is the first whose running count of kept columns reaches j + 1."""
    count = keep.long().cumsum(dim=-1)
    target = torch.arange(keep.shape[-1], device=keep.device)
    return (count[:, None, :] <= target[None, :, None]).sum(dim=-1)


def compact(x: Tensor, keep: Tensor) -> Tensor:
    """Moves the kept columns of x (batch, rows, F) to the front, in order; the rest becomes 0."""
    F = x.shape[-1]
    source = kept_index(keep)
    valid = source < F
    index = source.clamp(max=F - 1)[:, None, :] + x.isnan().long() * 0  # (B, R, F); not expand_as: see zeros_shaped
    gathered = x.gather(-1, index)
    return torch.where(valid[:, None, :], gathered, 0.0)


class Preprocessor(nn.Module):
    """Graph version of preprocess(): x (batch, rows, F), train_size int64 scalar ->
    (x (batch, rows, F) with the kept columns first, num_columns (batch,))."""

    def __init__(self):
        super().__init__()
        self.used_features = nn.Identity()  # (batch, F) bool, columns kept by DropConstantColumns
        self.standardized = nn.Identity()  # (batch, rows, F) (x − mean) / (std + ε), original order
        self.clipped = nn.Identity()  # (batch, rows, F) clamped to ±100
        self.sigma_clipped = nn.Identity()  # (batch, rows, F) after ClipSigma(4, log)
        self.output = nn.Identity()  # (batch, rows, F) kept columns first, 0 after them

    def forward(self, x: Tensor, train_size: Tensor) -> tuple[Tensor, Tensor]:
        train = torch.arange(x.shape[1], device=x.device)[None, :, None] < train_size
        train_x = torch.where(train, x, torch.inf)  # test rows: inf, which the statistics skip
        different = (train & (x != x[:, :1, :])).any(dim=1)
        all_nan = (~train | x.isnan()).all(dim=1)
        keep = self.used_features(different & ~all_nan | (train_size <= 1))

        mean, scale = standardize_stats(train_x)
        x = self.standardized((x - mean) / scale)
        x = self.clipped(x.clamp(-CLIP, CLIP))
        lower, upper = sigma_bounds(torch.where(train, x, torch.inf))
        x = self.sigma_clipped(log_clip(x, lower, upper))
        return self.output(compact(x, keep)), keep.sum(dim=-1)
