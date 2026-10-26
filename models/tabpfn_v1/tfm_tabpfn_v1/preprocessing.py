# Modified from automl/TabPFN (tabpfn_v1 branch): tabpfn/utils.py and preprocess_input in
# tabpfn/scripts/transformer_prediction_interface.py.
# Copyright 2022 The University of Freiburg. Licensed under the Apache License, Version 2.0.
"""TabPFN v1 input preprocessing for the 'none' transform (no power/quantile transform,
no ranking, no ensembling), normalized on the train rows only. Runs outside the ONNX graph."""
import torch
from torch import Tensor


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
