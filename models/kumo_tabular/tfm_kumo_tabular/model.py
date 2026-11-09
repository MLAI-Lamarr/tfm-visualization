# Modified from NVIDIA/structured-data-models (commit 30564cd): sdm/models/kumo/tabular/{model.py,
# row_embedding.py, cell_embedding.py, icl.py} and sdm/models/tabfm/cell_embedding.py.
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES; tabfm/cell_embedding.py Copyright 2026 Google LLC.
# Licensed under the Apache License, Version 2.0. See NOTICE.
"""Kumo Tabular forward pass (classifier), trimmed to what the released checkpoints use on
numerical features.

    cells   = CellEmbedding(x)                      (batch, rows, C, D)  one token per feature group
    cells  += y_emb(y) on train rows
    for e in 0..E-1:
        cells  = col_blocks[e](cells over rows)     induced attention down each column
        tokens = [readout tokens, cells]            (batch, rows, K + C, D)
        tokens = row_blocks[e](tokens over tokens)  attention across one row (RoPE positions);
                                                    the last block only updates the K readouts
    row     = RMSNorm(readout tokens).flatten()     (batch, rows, K·D)
    x       = row_project(row) + y_emb(y) on train rows
    for l in 0..L-1:  x = layers[l](x, keys = train rows)
    logits  = head(norm(x))                         (batch, rows, classes)

Kept: numerical cells (categorical weights are loaded but unused), classification. Dropped:
regression head, ECOC (at most 10 classes), KV caching, chunked/in-place buffers.

Differences in form, not in result: the train/test split (`train_size`) and the number of
valid columns (`num_columns`, after preprocessing drops constant columns) are tensors applied
as masks, like upstream's own `forward_train` path; all rows are queries in every layer
(upstream's last ICL layer computes only the test rows; train rows are extra outputs here).
Module and parameter names match upstream, so the checkpoint loads with strict=True.
"""
import torch
from torch import Tensor, nn

from .layers import (GatedLogScale, InducedTransformerBlock, LogScale, RMSNorm, RotaryEmbedding, TransformerBlock,
                     zeros_shaped)

# Released configs (upstream MODEL_KWARGS); only "small" is exported for now.
CONFIGS = {
    "small": dict(cell_channels=128, num_embedding_layers=4, num_embedding_heads=4, num_inducing_points=128,
                  group_size=3, num_frequencies=32, num_readout_tokens=4, icl_channels=512, num_icl_layers=12,
                  num_icl_heads=8),
}
NUM_CLASSES = 10


def row_mask(rows: int, train_size: Tensor, device) -> Tensor:
    """(rows,) bool, True for train rows (< train_size). Built from a tensor so the split stays dynamic."""
    return torch.arange(rows, device=device) < train_size


class CellEmbedding(nn.Module):
    """One token per feature group. Group c holds the features (c + 2^g − 1) mod C for g < G
    (G = 3: features c, c+1, c+3), circular over the valid columns. Missing values are imputed
    with the column's train mean, and a missingness projection is added:
        cell_c = Σ_g W · [sin(x_g f_g), cos(x_g f_g)] + G · b + W_nan · missing_c
    """

    def __init__(self, channels: int, group_size: int, num_frequencies: int):
        super().__init__()
        self.group_size = group_size
        self.num_freq = nn.Parameter(torch.zeros(group_size, num_frequencies))
        self.cat_freq = nn.Parameter(torch.zeros(group_size, num_frequencies))  # categorical: unused
        self.num_lin = nn.Linear(2 * num_frequencies, channels)
        self.cat_lin = nn.Linear(2 * num_frequencies, channels)  # categorical: unused
        self.nan_lin = nn.Linear(group_size, channels, bias=False)

        self.impute_mean = nn.Identity()  # (batch, 1, C) train-row mean per column, 0 if none
        self.grouped = nn.Identity()  # (batch, rows, C, G) the imputed values of each cell's group
        self.missing = nn.Identity()  # (batch, rows, C, G) bool, which of them were missing
        self.fourier = nn.Identity()  # (batch, rows, C, G, 2F) [sin(x f), cos(x f)]
        self.output = nn.Identity()  # (batch, rows, C, D)

    def group_index(self, num_columns: Tensor, columns: int) -> Tensor:
        """(batch, C, G) column index of each group member, circular over the valid columns."""
        shift = 2 ** torch.arange(self.group_size, device=num_columns.device) - 1  # 0, 1, 3
        index = torch.arange(columns, device=num_columns.device)[:, None] + shift  # (C, G)
        return index % num_columns[:, None, None]

    def forward(self, x: Tensor, train_size: Tensor, num_columns: Tensor) -> Tensor:
        """x (batch, rows, C) preprocessed, NaN = missing; num_columns (batch,) valid columns."""
        B, R, C = x.shape
        missing = x.isnan()
        train = row_mask(R, train_size, x.device)[None, :, None]
        observed = train & ~missing
        count = observed.sum(dim=1, keepdim=True)
        mean = torch.where(observed, x, 0.0).sum(dim=1, keepdim=True) / count.clamp(min=1)
        mean = self.impute_mean(torch.where(count > 0, mean, 0.0))
        x = torch.where(missing, mean, x)

        index = self.group_index(num_columns, C).flatten(1)[:, None, :] + zeros_shaped(x[..., :1], torch.long)
        grouped = self.grouped(x.gather(-1, index).unflatten(-1, (C, self.group_size)))
        missing = self.missing(missing.gather(-1, index).unflatten(-1, (C, self.group_size)))

        angle = grouped[..., None] * self.num_freq  # (B, R, C, G, F)
        fourier = self.fourier(torch.cat([angle.sin(), angle.cos()], dim=-1))
        out = nn.functional.linear(fourier, self.num_lin.weight).sum(dim=-2) + self.group_size * self.num_lin.bias
        return self.output(out + self.nan_lin(missing.to(out.dtype)))


class RowEmbedding(nn.Module):
    """Cells -> one vector per row: E rounds of column-wise induced attention and row-wise
    attention over [K readout tokens, cells]; the readout tokens become the row vector."""

    def __init__(self, num_classes: int, channels: int, num_layers: int, num_heads: int, group_size: int,
                 num_frequencies: int, num_inducing_points: int, num_readout_tokens: int):
        super().__init__()
        self.channels = channels
        self.cell_embedding = CellEmbedding(channels, group_size, num_frequencies)
        self.y_emb = nn.Embedding(num_classes, channels)
        self.readout_token = nn.Parameter(torch.zeros(num_readout_tokens, channels))
        rope = RotaryEmbedding(channels // num_heads)  # one module shared by every row block
        self.col_blocks = nn.ModuleList(
            InducedTransformerBlock(
                channels, num_inducing_points,
                inducing_block=TransformerBlock(channels, num_heads, LogScale(num_heads)),
                output_block=TransformerBlock(channels, num_heads, None))
            for _ in range(num_layers))
        self.row_blocks = nn.ModuleList(
            TransformerBlock(channels, num_heads, GatedLogScale(channels // num_heads, num_heads, 64), rope)
            for _ in range(num_layers))
        self.norm = RMSNorm(channels)

        self.label = nn.Identity()  # (batch, rows, 1, D) label embedding, 0 on test rows
        self.cells = nn.Identity()  # (batch, rows, C, D) cell tokens with the label added
        self.tokens = nn.Identity()  # (batch, rows, K, D) readout tokens after the last row block
        self.output = nn.Identity()  # (batch, rows, K·D) the row vector
        n = len(self.col_blocks)
        self.col_input = nn.ModuleList(nn.Identity() for _ in range(n))  # (batch, C, rows, D) cells per column
        self.col_output = nn.ModuleList(nn.Identity() for _ in range(n))  # (batch, C, rows, D)
        self.row_input = nn.ModuleList(nn.Identity() for _ in range(n))  # (batch, rows, K + C, D)
        self.row_output = nn.ModuleList(nn.Identity() for _ in range(n))  # (batch, rows, K + C or K, D)

    def forward(self, x: Tensor, y: Tensor, train_size: Tensor, num_columns: Tensor) -> Tensor:
        B, R, C = x.shape
        K = self.readout_token.shape[0]
        train = row_mask(R, train_size, x.device)
        cells = self.cell_embedding(x, train_size, num_columns)
        label = self.y_emb(y.clamp(min=0).long())[..., None, :] * train[None, :, None, None]
        cells = self.cells(cells + self.label(label))

        readout = self.readout_token + zeros_shaped(x[..., :1, None])  # (B, R, K, D)
        token_mask = torch.arange(K + C, device=x.device) < (K + num_columns)[:, None, None]  # (B, 1, K + C)
        token_len = (K + num_columns)[:, None]  # (B, 1)
        for i, (col_block, row_block) in enumerate(zip(self.col_blocks, self.row_blocks)):
            cols = self.col_input[i](cells.transpose(1, 2))  # (B, C, R, D)
            cols = self.col_output[i](col_block(cols, cols, train, train_size))
            tokens = self.row_input[i](torch.cat([readout, cols.transpose(1, 2)], dim=2))
            last = i == len(self.row_blocks) - 1
            tokens = self.row_output[i](row_block(tokens[:, :, :K] if last else tokens, tokens, token_mask, token_len))
            readout, cells = tokens[:, :, :K], tokens[:, :, K:]
        return self.output(self.norm(self.tokens(readout)).flatten(-2))


class ICLBlock(nn.Module):
    """In-context learning over row vectors: train rows get the label embedding, every row
    attends to the train rows only, then the head maps each row to class logits."""

    def __init__(self, num_classes: int, out_channels: int, channels: int, num_layers: int, num_heads: int):
        super().__init__()
        self.y_emb = nn.Embedding(num_classes, channels)
        self.layers = nn.ModuleList(TransformerBlock(channels, num_heads, LogScale(num_heads))
                                    for _ in range(num_layers))
        self.norm = RMSNorm(channels)
        self.head = nn.Sequential(nn.Linear(channels, 2 * channels), nn.GELU(),
                                  nn.Linear(2 * channels, out_channels))

        self.label = nn.Identity()  # (batch, rows, D) label embedding, 0 on test rows
        self.input = nn.Identity()  # (batch, rows, D) row vectors + label = layer 0's input
        self.normed = nn.Identity()  # (batch, rows, D) norm(x) before the head
        self.head_hidden = nn.Identity()  # (batch, rows, 2D) after GELU
        self.logits = nn.Identity()  # (batch, rows, out)

    def decode(self, x: Tensor) -> Tensor:
        """The prediction head: norm -> Linear -> GELU -> Linear (also applied to every layer's
        output by the exporter's logit lens)."""
        return self.head[2](self.head[1](self.head[0](self.norm(x))))

    def forward(self, x: Tensor, y: Tensor, train_size: Tensor) -> Tensor:
        train = row_mask(x.shape[1], train_size, x.device)
        x = self.input(x + self.label(self.y_emb(y.clamp(min=0).long()) * train[None, :, None]))
        for layer in self.layers:
            x = layer(x, x, train, train_size)
        h = self.normed(self.norm(x))
        h = self.head_hidden(self.head[1](self.head[0](h)))
        return self.logits(self.head[2](h))


class KumoTabular(nn.Module):
    """Upstream `_KumoTabular` for classification. forward(x, y, train_size, num_columns):
    x (batch, rows, C) preprocessed features, train rows first; y (batch, rows) class index
    (only train rows are read); train_size int64 scalar; num_columns (batch,) valid columns
    (default: all). Returns logits (batch, rows, 10) for every row."""

    def __init__(self, cell_channels: int, num_embedding_layers: int, num_embedding_heads: int,
                 num_inducing_points: int, group_size: int, num_frequencies: int, num_readout_tokens: int,
                 icl_channels: int, num_icl_layers: int, num_icl_heads: int, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.row_embedding = RowEmbedding(num_classes, cell_channels, num_embedding_layers, num_embedding_heads,
                                          group_size, num_frequencies, num_inducing_points, num_readout_tokens)
        assert cell_channels * num_readout_tokens == icl_channels, "only configs without row_project are ported"
        self.row_project = nn.Identity()
        self.icl_block = ICLBlock(num_classes, num_classes, icl_channels, num_icl_layers, num_icl_heads)

    def forward(self, x: Tensor, y: Tensor, train_size: Tensor, num_columns: Tensor | None = None) -> Tensor:
        if num_columns is None:
            num_columns = torch.full((x.shape[0],), x.shape[2], dtype=torch.int64, device=x.device)
        rows = self.row_project(self.row_embedding(x, y, train_size, num_columns))
        return self.icl_block(rows, y, train_size)
