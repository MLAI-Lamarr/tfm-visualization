# Modified from automl/TabPFN (tabpfn_v1 branch): tabpfn/utils.py and preprocess_input in
# tabpfn/scripts/transformer_prediction_interface.py.
# Copyright 2022 The University of Freiburg. Licensed under the Apache License, Version 2.0.
"""TabPFN v1 input preprocessing for the 'none' transform (no power/quantile transform,
no ranking, no ensembling), normalized on the train rows only.

preprocess() follows the original step by step, one batch member at a time. Preprocessor is the
same computation as an nn.Module for the ONNX graph."""
import torch
from torch import Tensor, nn

from .model import train_row_mask


def torch_masked_mean(x, mask, dim=0):
    num = torch.where(mask, torch.full_like(x, 1), torch.full_like(x, 0)).sum(dim=dim)
    value = torch.where(mask, x, torch.full_like(x, 0)).sum(dim=dim)
    return value / num


def torch_masked_std(x, mask, dim=0):
    num = torch.where(mask, torch.full_like(x, 1), torch.full_like(x, 0)).sum(dim=dim)
    value = torch.where(mask, x, torch.full_like(x, 0)).sum(dim=dim)
    mean = value / num
    mean_broadcast = torch.repeat_interleave(mean.unsqueeze(dim), x.shape[dim], dim=dim)
    quadratic_difference_from_mean = torch.square(torch.where(mask, mean_broadcast - x, torch.full_like(x, 0)))
    return torch.sqrt(torch.sum(quadratic_difference_from_mean, dim=dim) / (num - 1))


def torch_nanmean(x, dim=0):
    return torch_masked_mean(x, ~torch.isnan(x), dim=dim)


def torch_nanstd(x, dim=0):
    return torch_masked_std(x, ~torch.isnan(x), dim=dim)


def normalize_data(data, normalize_positions=-1):
    if normalize_positions > 0:
        mean = torch_nanmean(data[:normalize_positions], dim=0)
        std = torch_nanstd(data[:normalize_positions], dim=0) + .000001
    else:
        mean = torch_nanmean(data, dim=0)
        std = torch_nanstd(data, dim=0) + .000001
    data = (data - mean) / std
    data = torch.clip(data, min=-100, max=100)
    return data


def remove_outliers(X, n_sigma=4, normalize_positions=-1):
    # Expects T, B, H
    assert len(X.shape) == 3, "X must be T,B,H"

    data = X if normalize_positions == -1 else X[:normalize_positions]

    data_mean, data_std = torch_nanmean(data, dim=0), torch_nanstd(data, dim=0)
    cut_off = data_std * n_sigma
    lower, upper = data_mean - cut_off, data_mean + cut_off

    mask = (data <= upper) & (data >= lower) & ~torch.isnan(data)
    data_mean, data_std = torch_masked_mean(data, mask), torch_masked_std(data, mask)

    cut_off = data_std * n_sigma
    lower, upper = data_mean - cut_off, data_mean + cut_off

    X = torch.maximum(-torch.log(1 + torch.abs(X)) + lower, X)
    X = torch.minimum(torch.log(1 + torch.abs(X)) + upper, X)
    return X


def normalize_by_used_features_f(x, num_features_used, num_features, normalize_with_sqrt=False):
    if normalize_with_sqrt:
        return x / (num_features_used / num_features) ** (1 / 2)
    return x / (num_features_used / num_features)


def preprocess(x: Tensor, train_size: int, max_features: int = 100) -> Tensor:
    """x: (rows, 1, features) raw, train rows first -> (rows, 1, max_features) model input.

    Same steps as preprocess_input with preprocess_transform='none': normalize on the train
    rows, drop features that are constant on the train rows, remove outliers, rescale by the
    number of used features, zero-pad to max_features.
    """
    assert x.shape[1] == 1, "one batch member at a time"
    assert x.shape[2] <= max_features
    x = normalize_data(x, normalize_positions=train_size)
    x = x[:, 0, :]
    sel = [len(torch.unique(x[0:train_size, col])) > 1 for col in range(x.shape[1])]
    x = x[:, sel].unsqueeze(1)
    x = remove_outliers(x, normalize_positions=train_size)
    x = normalize_by_used_features_f(x, x.shape[-1], max_features)
    return torch.nn.functional.pad(x, (0, max_features - x.shape[-1]))


def masked_mean_std(x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """torch_masked_mean / torch_masked_std over dim 0, with broadcasting instead of
    repeat_interleave so the row count stays dynamic in ONNX."""
    num = mask.sum(dim=0)
    mean = torch.where(mask, x, torch.zeros_like(x)).sum(dim=0) / num
    sq = torch.square(torch.where(mask, mean - x, torch.zeros_like(x)))
    return mean, torch.sqrt(sq.sum(dim=0) / (num - 1))


class Preprocessor(nn.Module):
    """Graph version of preprocess() for all batch members at once. The train/test split is a
    tensor applied as a mask, and the feature selection is a mask plus a gather, so the row
    count, feature count and split stay dynamic in ONNX. Intermediates go through named
    nn.Identity hook points.

    Same steps and constants as preprocess(), except that features beyond max_features are
    dropped instead of raising. The feature selection reproduces len(torch.unique(train
    values)) > 1, where every NaN counts as a value of its own: a feature is kept when its
    non-NaN train values differ, or when its train rows hold two NaNs, or a NaN and a value.
    """

    def __init__(self, max_features: int = 100, n_sigma: float = 4.0):
        super().__init__()
        self.max_features = max_features
        self.n_sigma = n_sigma
        self.normalized = nn.Identity()  # (rows, batch, F) normalized on train rows, clipped to ±100
        self.used_features = nn.Identity()  # (batch, F) bool, False for features constant on train rows
        self.outliers_removed = nn.Identity()  # (rows, batch, F) after remove_outliers
        self.output = nn.Identity()  # (rows, batch, max_features) model input

    def forward(self, x: Tensor, train_size: Tensor) -> Tensor:
        """x: (rows, batch, F) raw, train rows first. Returns (rows, batch, max_features)."""
        is_train = train_row_mask(x.shape[0], train_size, x.device)[:, None, None]

        # normalize_data on the train rows
        mean, std = masked_mean_std(x, is_train & ~torch.isnan(x))
        x = self.normalized(torch.clip((x - mean) / (std + .000001), min=-100, max=100))

        # features with more than one unique train value, each NaN counting as its own value
        # (torch.unique's count in the original)
        train_values = is_train & ~torch.isnan(x)
        hi = torch.where(train_values, x, torch.full_like(x, -torch.inf)).amax(dim=0)
        lo = torch.where(train_values, x, torch.full_like(x, torch.inf)).amin(dim=0)
        train_nans = (is_train & torch.isnan(x)).sum(dim=0)
        has_value = train_values.any(dim=0).long()
        used = self.used_features((hi > lo) | (train_nans + has_value >= 2))

        # remove_outliers, per feature, so it can run before the selection
        data_mean, data_std = masked_mean_std(x, train_values)
        cut_off = data_std * self.n_sigma
        inliers = train_values & (x <= data_mean + cut_off) & (x >= data_mean - cut_off)
        data_mean, data_std = masked_mean_std(x, inliers)
        cut_off = data_std * self.n_sigma
        lower, upper = data_mean - cut_off, data_mean + cut_off
        x = torch.maximum(-torch.log(1 + torch.abs(x)) + lower, x)
        x = self.outliers_removed(torch.minimum(torch.log(1 + torch.abs(x)) + upper, x))

        # normalize_by_used_features_f
        num_used = used.sum(dim=-1).to(x.dtype)  # (batch,)
        x = x / (num_used / self.max_features)[None, :, None]

        # move the used features to the front in their original order and zero-pad: output
        # slot j takes the feature whose rank among the used features is j
        rank = torch.cumsum(used.long(), dim=-1) - 1  # (batch, F)
        slots = torch.arange(self.max_features, device=x.device)
        match = used[:, :, None] & (rank[:, :, None] == slots)  # (batch, F, max_features)
        source = match.float().argmax(dim=1)  # (batch, max_features)
        gathered = torch.gather(x, 2, source[None].expand(x.shape[0], -1, -1))
        return self.output(torch.where(match.any(dim=1)[None], gathered, torch.zeros_like(gathered)))
