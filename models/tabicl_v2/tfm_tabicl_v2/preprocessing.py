# Modified from soda-inria/tabicl 2.2.0: src/tabicl/_sklearn/preprocessing.py (TransformToNumerical,
# UniqueFeatureFilter, CustomStandardScaler, OutlierRemover, PreprocessingPipeline, EnsembleGenerator) and
# src/tabicl/_sklearn/regressor.py (y_scaler_). Copyright (c) 2025, Soda team @ Inria. BSD 3-Clause License.
# See NOTICE.
"""TabICLv2's preprocessing for one ensemble member without augmentation.

Upstream (TabICLClassifier / TabICLRegressor.fit + predict) on numerical features:
    SimpleImputer(mean)            missing values -> the column's train mean (0 if all missing)
    UniqueFeatureFilter            drop columns with one distinct train value (keep the first if all would go)
    per member: CustomStandardScaler    (x − mean) / (std + 1e-6), clipped to ±100
                normalization           "none" here ("power" = Yeo-Johnson, fitted numerically, is left out)
                OutlierRemover(4)       two-stage 4σ bounds, soft clip by log1p(|x|)
                feature / class shuffle left out (identity order)
Every statistic is fitted on the train rows and applied to all rows. The regressor also standardizes
the target with the train mean and population std (sklearn StandardScaler) and maps its output back.

`preprocess()` is the step-by-step reference in float64 on one table. `Preprocessor` is the graph
version: float32, a batch of tables, the split as a tensor, and dropped columns removed by a gather
that moves the kept columns to the front (the rest is 0 and `num_columns` says how many are valid).
"""
import torch
from torch import Tensor, nn

CLIP = 100.0
STANDARDIZE_EPS = 1e-6
OUTLIER_THRESHOLD = 4.0
MIN_STD = 1e-6


def masked_mean(x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Mean over dim -2 of the entries where mask is True (0 if none), and their count."""
    count = mask.sum(dim=-2, keepdim=True)
    total = torch.where(mask, x, 0.0).sum(dim=-2, keepdim=True)
    return torch.where(count > 0, total / count.clamp(min=1), 0.0), count


def masked_std(x: Tensor, mask: Tensor, mean: Tensor, count: Tensor, ddof: int | Tensor) -> Tensor:
    """Standard deviation over dim -2 where mask is True; ddof=1 needs at least two entries (else 0)."""
    var = torch.where(mask, (x - mean).square(), 0.0).sum(dim=-2, keepdim=True)
    return (var / (count - ddof).clamp(min=1)).sqrt()


def impute(x: Tensor, train: Tensor) -> tuple[Tensor, Tensor]:
    """SimpleImputer(strategy="mean", keep_empty_features=True) fitted on the train rows: (x, mean)."""
    mean, _ = masked_mean(x, train & ~x.isnan())
    return torch.where(x.isnan(), mean, x), mean


def outlier_bounds(x: Tensor, train: Tensor) -> tuple[Tensor, Tensor]:
    """OutlierRemover.fit: mean ± 4 std (sample std unless one row, at least 1e-6) of the train values
    within the first mean ± 4 std."""
    def stats(mask):
        mean, count = masked_mean(x, mask)
        ddof = (train.sum() > 1).long()  # a tensor: the split is dynamic in the graph
        return mean, masked_std(x, mask, mean, count, ddof).clamp(min=MIN_STD)

    mean, std = stats(train)
    inside = train & (x >= mean - OUTLIER_THRESHOLD * std) & (x <= mean + OUTLIER_THRESHOLD * std)
    mean, std = stats(inside)
    return mean - OUTLIER_THRESHOLD * std, mean + OUTLIER_THRESHOLD * std


def soft_clip(x: Tensor, lower: Tensor, upper: Tensor) -> Tensor:
    """OutlierRemover.transform: x = max(L − log1p|x|, x), then x = min(U + log1p|x|, x)."""
    x = torch.maximum(lower - x.abs().log1p(), x)
    return torch.minimum(upper + x.abs().log1p(), x)


def standardize_stats(x: Tensor, train: Tensor) -> tuple[Tensor, Tensor]:
    """CustomStandardScaler.fit: train mean and population std + 1e-6."""
    mean, count = masked_mean(x, train)
    return mean, masked_std(x, train, mean, count, ddof=0) + STANDARDIZE_EPS


def preprocess(x: Tensor, train_size: int) -> Tensor:
    """Reference: x (rows, F) raw features (NaN = missing), train rows first -> (rows, F_kept) float32."""
    x = x.to(torch.float64)
    train = torch.zeros(x.shape[0], 1, dtype=torch.bool)
    train[:train_size] = True
    x, _ = impute(x, train)
    if train_size <= 1:
        keep = torch.ones(x.shape[1], dtype=torch.bool)
    else:
        keep = torch.tensor([len(torch.unique(x[:train_size, j])) > 1 for j in range(x.shape[1])])
        if not keep.any():
            keep[0] = True
    x = x[:, keep]
    mean, scale = standardize_stats(x, train)
    x = ((x - mean) / scale).clamp(-CLIP, CLIP)
    lower, upper = outlier_bounds(x, train)
    return soft_clip(x, lower, upper).to(torch.float32)


def scale_target(y: Tensor, train_size: int) -> tuple[Tensor, float, float]:
    """Reference: sklearn StandardScaler on the train targets -> (scaled y (rows,), mean, scale)."""
    y = y.to(torch.float64)
    mean = y[:train_size].mean()
    scale = y[:train_size].std(correction=0)
    scale = torch.where(scale < 10 * torch.finfo(torch.float64).eps, 1.0, scale)
    return ((y - mean) / scale).to(torch.float32), float(mean), float(scale)


def kept_index(keep: Tensor) -> Tensor:
    """(batch, F) bool -> (batch, F) int64: the original index of the j-th kept column, F where
    there is none. The j-th kept column is the first whose running count of kept columns reaches j + 1."""
    count = keep.long().cumsum(dim=-1)
    target = (count[:1] * 0 + 1).cumsum(dim=-1) - 1  # 0..F-1 counted from the data (not arange of a shape)
    return (count[:, None, :] <= target[0][None, :, None]).sum(dim=-1)


def compact(x: Tensor, keep: Tensor) -> Tensor:
    """Moves the kept columns of x (batch, rows, F) to the front, in order; the rest becomes 0."""
    F = x.shape[-1]
    source = kept_index(keep)
    valid = source < F
    index = source.clamp(max=F - 1)[:, None, :] + x.isnan().long() * 0  # (B, R, F); not expand_as
    return torch.where(valid[:, None, :], x.gather(-1, index), 0.0)


class Preprocessor(nn.Module):
    """Graph version of preprocess(): x (batch, rows, F) raw (NaN = missing), train_size int64 scalar ->
    (x (batch, rows, F) with the kept columns first and 0 after them, num_columns (batch,))."""

    def __init__(self):
        super().__init__()
        self.impute_mean = nn.Identity()  # (batch, 1, F) train mean per column, 0 if none
        self.imputed = nn.Identity()  # (batch, rows, F) missing values replaced by it
        self.used_features = nn.Identity()  # (batch, F) bool, columns with more than one distinct train value
        self.standardized = nn.Identity()  # (batch, rows, F) (x − mean) / (std + ε), clipped to ±100
        self.outliers_clipped = nn.Identity()  # (batch, rows, F) after the 4σ soft clip
        self.output = nn.Identity()  # (batch, rows, F) kept columns first, 0 after them

    def forward(self, x: Tensor, train_size: Tensor) -> tuple[Tensor, Tensor]:
        train = torch.arange(x.shape[1], device=x.device)[None, :, None] < train_size  # (1, R, 1)
        x, mean = impute(x, train)
        x = self.imputed(x)
        self.impute_mean(mean)
        keep = (train & (x != x[:, :1, :])).any(dim=1) | (train_size <= 1)  # (B, F)
        first = (keep.long().cumsum(dim=-1) * 0 + 1).cumsum(dim=-1) == 1  # (B, F) True at column 0
        keep = self.used_features(keep | (first & ~keep.any(dim=-1, keepdim=True)))

        mean, scale = standardize_stats(x, train)
        x = self.standardized(((x - mean) / scale).clamp(-CLIP, CLIP))
        lower, upper = outlier_bounds(x, train)
        x = self.outliers_clipped(soft_clip(x, lower, upper))
        return self.output(compact(x, keep)), keep.sum(dim=-1)


class TargetScaler(nn.Module):
    """Graph version of scale_target(): y (batch, rows) raw targets (NaN = unknown, only train rows are
    read), train_size -> (scaled y, mean (batch, 1), scale (batch, 1))."""

    def __init__(self):
        super().__init__()
        self.mean = nn.Identity()  # (batch, 1) train target mean
        self.scale = nn.Identity()  # (batch, 1) train target population std (1 if constant)
        self.output = nn.Identity()  # (batch, rows) (y − mean) / scale

    def forward(self, y: Tensor, train_size: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        train = (torch.arange(y.shape[1], device=y.device) < train_size)[None, :, None]
        y3 = y[..., None]  # (B, R, 1): the masked statistics reduce dim -2
        mask = train & ~y3.isnan()
        mean, count = masked_mean(y3, mask)
        scale = masked_std(y3, mask, mean, count, ddof=0)
        scale = torch.where(scale < 10 * torch.finfo(torch.float32).eps, 1.0, scale)
        mean, scale = self.mean(mean[..., 0]), self.scale(scale[..., 0])
        return self.output((y - mean) / scale), mean, scale
