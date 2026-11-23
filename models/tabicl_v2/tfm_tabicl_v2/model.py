# Modified from soda-inria/tabicl 2.2.0: src/tabicl/_model/{tabicl.py, embedding.py, interaction.py,
# learning.py, encoders.py}. Copyright (c) 2025, Soda team @ Inria. BSD 3-Clause License. See NOTICE.
"""TabICLv2 forward pass (classifier and regressor), trimmed to what the released v2 checkpoints use.

    cells  = in_linear(group(x))                     (batch, rows, C, E)  cell c = features (c+1, c+2, c+4) mod C
    cells += y_encoder(y) on train rows              one-hot class / scaled target
    for b in 0..2:  cells = tf_col.blocks[b](cells down each column)
                                                     ISAB: 128 points attend to the train rows (QASSMax), then
                                                     every row attends to the points
    tokens = [cls_tokens, cells]                     (batch, rows, 4 + C, E)
    for b in 0..2:  tokens = tf_row.blocks[b](tokens across the row, RoPE positions)
                                                     the last block only updates the 4 CLS tokens
    R      = out_ln(cls).flatten()                   (batch, rows, 4·E = 512)
    R     += y_encoder(y) on train rows
    for l in 0..11:  R = tf_icl.blocks[l](R, keys = train rows, QASSMax with n = train rows)
    out    = decoder(ln(R))                          (batch, rows, 10 logits | 999 quantiles)

Kept: numerical features, at most max_classes (10) classes, feature grouping "same", target-aware
column embedding, non-affine embedding, pre-norm (with or without LayerNorm bias: the regressor has
none). Dropped: mixed-radix ensembles and hierarchical classification (> 10 classes), KV / repr
caches, the InferenceManager (automatic batching, offloading), training paths, other configs.

Differences in form, not in result: the 4 CLS slots, which upstream pads with -100 so the column
transformer skips them, are not computed in the column embedding; the train/test split
(`train_size`) and the number of valid columns (`num_columns`, after preprocessing drops constant
columns) are tensors applied as masks (upstream slices `[:train_size]` and has exactly C columns);
the SSMax length n is the train size as a tensor. Module and parameter names match upstream, so
the checkpoints load with strict=True.
"""
import torch
from torch import Tensor, nn

from .layers import (InducedSelfAttentionBlock, MultiheadAttentionBlock, OneHotAndLinear, RotaryEmbedding,
                     zeros_shaped)

# The config both released v2 checkpoints share; bias_free_ln and max_classes differ (from the checkpoint).
V2_CONFIG = dict(num_quantiles=999, embed_dim=128, col_num_blocks=3, col_nhead=8, col_num_inds=128, col_affine=False,
                 col_feature_group="same", col_feature_group_size=3, col_target_aware=True,
                 col_ssmax="qassmax-mlp-elementwise", row_num_blocks=3, row_nhead=8, row_num_cls=4,
                 row_rope_base=100000, row_rope_interleaved=False, icl_num_blocks=12, icl_nhead=8,
                 icl_ssmax="qassmax-mlp-elementwise", ff_factor=2, dropout=0.0, activation="gelu", norm_first=True,
                 recompute=False)
CONFIG_KEYS = ("max_classes", "num_quantiles", "embed_dim", "col_num_blocks", "col_nhead", "col_num_inds",
               "col_feature_group_size", "row_num_blocks", "row_nhead", "row_num_cls", "row_rope_base",
               "icl_num_blocks", "icl_nhead", "ff_factor", "bias_free_ln")


def check_config(config: dict) -> dict:
    """The checkpoint config as TabICL's arguments; fails on anything this port does not implement."""
    for key, value in V2_CONFIG.items():
        if config.get(key) != value:
            raise ValueError(f"config {key}={config.get(key)!r}: only {value!r} is ported")
    if config["max_classes"] not in (0, 10):
        raise ValueError(f"max_classes={config['max_classes']}: only 10 (classifier) and 0 (regressor) are ported")
    return {k: config[k] for k in CONFIG_KEYS}


def row_mask(rows: int, train_size: Tensor, device) -> Tensor:
    """(rows,) bool, True for train rows (< train_size). Built from a tensor so the split stays dynamic."""
    return torch.arange(rows, device=device) < train_size


class SetTransformer(nn.Module):
    def __init__(self, num_blocks: int, d_model: int, nhead: int, dim_feedforward: int, num_inds: int,
                 bias_free_ln: bool):
        super().__init__()
        self.blocks = nn.ModuleList(InducedSelfAttentionBlock(d_model, nhead, dim_feedforward, num_inds, bias_free_ln)
                                    for _ in range(num_blocks))


class Encoder(nn.Module):
    def __init__(self, num_blocks: int, d_model: int, nhead: int, dim_feedforward: int, bias_free_ln: bool,
                 ssmax: bool = False, rope_base: float | None = None):
        super().__init__()
        self.blocks = nn.ModuleList(MultiheadAttentionBlock(d_model, nhead, dim_feedforward, bias_free_ln, ssmax)
                                    for _ in range(num_blocks))
        self.rope = RotaryEmbedding(d_model // nhead, rope_base) if rope_base is not None else None


class ColEmbedding(nn.Module):
    """Distribution-aware cell embedding: one token per cell (feature group), made aware of the other
    rows of its column by the set transformer. Cell c groups the features (c + 2^i) mod C, i < 3
    (c+1, c+2, c+4), circular over the valid columns."""

    def __init__(self, embed_dim: int, num_blocks: int, nhead: int, num_inds: int, group_size: int,
                 max_classes: int, ff_factor: int, bias_free_ln: bool):
        super().__init__()
        self.group_size = group_size
        self.in_linear = nn.Linear(group_size, embed_dim)  # upstream SkippableLinear (skip value unused here)
        self.tf_col = SetTransformer(num_blocks, embed_dim, nhead, embed_dim * ff_factor, num_inds, bias_free_ln)
        self.y_encoder = OneHotAndLinear(max_classes, embed_dim) if max_classes > 0 else nn.Linear(1, embed_dim)

        self.group_index = nn.Identity()  # (batch, C, G) int64, the column of each cell member
        self.grouped = nn.Identity()  # (batch, rows, C, G) each cell's values
        self.projected = nn.Identity()  # (batch, rows, C, E) in_linear(grouped)
        self.label = nn.Identity()  # (batch, rows, 1, E) label embedding, 0 on test rows
        self.cells = nn.Identity()  # (batch, rows, C, E) projected + label: the set transformer's input
        self.output = nn.Identity()  # (batch, rows, C, E)

    def index(self, num_columns: Tensor, x: Tensor) -> Tensor:
        """(batch, C, G) column index of each group member, circular over the valid columns."""
        shift = 2 ** torch.arange(self.group_size, device=x.device)  # 1, 2, 4
        column = (zeros_shaped(x[:, 0, :], torch.long) + 1).cumsum(dim=-1) - 1  # (B, C) 0..C-1 from the data
        return (column[..., None] + shift) % num_columns[:, None, None]

    def label_embedding(self, y: Tensor) -> Tensor:
        return self.y_encoder(y) if isinstance(self.y_encoder, OneHotAndLinear) else self.y_encoder(y[..., None])

    def forward(self, x: Tensor, y: Tensor, train_size: Tensor, num_columns: Tensor) -> Tensor:
        B, R, C = x.shape
        train = row_mask(R, train_size, x.device)
        index = self.group_index(self.index(num_columns, x))
        flat = index.flatten(1)[:, None, :] + zeros_shaped(x[..., :1], torch.long)  # (B, R, C·G)
        grouped = self.grouped(x.gather(-1, flat).unflatten(-1, (C, self.group_size)))
        src = self.projected(self.in_linear(grouped))
        label = self.label(self.label_embedding(y)[:, :, None, :] * train[None, :, None, None])
        cols = self.cells(src + label).transpose(1, 2)  # (B, C, R, E)
        for block in self.tf_col.blocks:
            cols = block(cols, train, train_size)
        return self.output(cols.transpose(1, 2))


class RowInteraction(nn.Module):
    """Attention across each row over [4 CLS tokens, cells] with RoPE positions; the last block only
    updates the CLS tokens, whose normalized concatenation is the row vector."""

    def __init__(self, embed_dim: int, num_blocks: int, nhead: int, num_cls: int, rope_base: float, ff_factor: int,
                 bias_free_ln: bool):
        super().__init__()
        self.num_cls = num_cls
        self.tf_row = Encoder(num_blocks, embed_dim, nhead, embed_dim * ff_factor, bias_free_ln, rope_base=rope_base)
        self.cls_tokens = nn.Parameter(torch.empty(num_cls, embed_dim))
        self.out_ln = nn.LayerNorm(embed_dim, bias=not bias_free_ln)

        self.tokens = nn.Identity()  # (batch, rows, K + C, E) [cls_tokens, cells]: block 0's input
        self.cls = nn.Identity()  # (batch, rows, K, E) CLS tokens after the last block
        self.output = nn.Identity()  # (batch, rows, K·E) out_ln(cls).flatten()

    def forward(self, cells: Tensor, num_columns: Tensor) -> Tensor:
        K, C = self.num_cls, cells.shape[2]
        cls = self.cls_tokens + zeros_shaped(cells[..., :1, :1])  # (B, R, K, E)
        tokens = self.tokens(torch.cat([cls, cells], dim=2))
        token =(zeros_shaped(tokens[:, 0, :, 0], torch.long) + 1).cumsum(dim=-1) - 1  # (B, K + C) 0.. from the data
        key_mask = (token < (K + num_columns)[:, None])[:, None, :]  # (B, 1, K + C)
        rope = self.tf_row.rope
        blocks = self.tf_row.blocks
        for block in blocks[:-1]:
            tokens = block(tokens, tokens, key_mask, rope=rope)
        cls = self.cls(blocks[-1](tokens[:, :, :K], tokens, key_mask, rope=rope))
        return self.output(self.out_ln(cls).flatten(-2))


class ICLearning(nn.Module):
    """In-context learning over row vectors: train rows get the label embedding, every row attends to
    the train rows only (QASSMax with n = train rows), then ln + decoder map each row to the output."""

    def __init__(self, max_classes: int, out_dim: int, d_model: int, num_blocks: int, nhead: int, ff_factor: int,
                 bias_free_ln: bool):
        super().__init__()
        self.tf_icl = Encoder(num_blocks, d_model, nhead, d_model * ff_factor, bias_free_ln, ssmax=True)
        self.ln = nn.LayerNorm(d_model, bias=not bias_free_ln)
        self.y_encoder = OneHotAndLinear(max_classes, d_model) if max_classes > 0 else nn.Linear(1, d_model)
        self.decoder = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, out_dim))

        self.label = nn.Identity()  # (batch, rows, D) label embedding, 0 on test rows
        self.input = nn.Identity()  # (batch, rows, D) row vectors + label = layer 0's input
        self.normed = nn.Identity()  # (batch, rows, D) ln(R) before the decoder
        self.decoder_hidden = nn.Identity()  # (batch, rows, 2D) after GELU
        self.output = nn.Identity()  # (batch, rows, out) logits | raw quantiles (scaled target units)

    def label_embedding(self, y: Tensor) -> Tensor:
        return self.y_encoder(y) if isinstance(self.y_encoder, OneHotAndLinear) else self.y_encoder(y[..., None])

    def decode(self, x: Tensor) -> Tensor:
        """ln -> decoder (also applied to every layer's output by the exporter's logit lens)."""
        return self.decoder(self.ln(x))

    def forward(self, R: Tensor, y: Tensor, train_size: Tensor) -> Tensor:
        train = row_mask(R.shape[1], train_size, R.device)
        x = self.input(R + self.label(self.label_embedding(y) * train[None, :, None]))
        for block in self.tf_icl.blocks:
            x = block(x, x, train, train_size)
        h = self.normed(self.ln(x))
        h = self.decoder_hidden(self.decoder[1](self.decoder[0](h)))
        return self.output(self.decoder[2](h))


class TabICL(nn.Module):
    """Upstream TabICL for the v2 checkpoints. forward(x, y, train_size, num_columns): x (batch, rows, C)
    preprocessed features, train rows first; y (batch, rows) class index (classifier) or standardized
    target (regressor), only train rows are read (others may be anything finite); train_size int64
    scalar; num_columns (batch,) valid columns (default: all). Returns (batch, rows, 10 | 999) for every row."""

    def __init__(self, max_classes: int, num_quantiles: int, embed_dim: int, col_num_blocks: int, col_nhead: int,
                 col_num_inds: int, col_feature_group_size: int, row_num_blocks: int, row_nhead: int,
                 row_num_cls: int, row_rope_base: float, icl_num_blocks: int, icl_nhead: int, ff_factor: int,
                 bias_free_ln: bool):
        super().__init__()
        self.max_classes = max_classes
        out_dim = max_classes if max_classes > 0 else num_quantiles
        self.col_embedder = ColEmbedding(embed_dim, col_num_blocks, col_nhead, col_num_inds, col_feature_group_size,
                                         max_classes, ff_factor, bias_free_ln)
        self.row_interactor = RowInteraction(embed_dim, row_num_blocks, row_nhead, row_num_cls, row_rope_base,
                                             ff_factor, bias_free_ln)
        self.icl_predictor = ICLearning(max_classes, out_dim, embed_dim * row_num_cls, icl_num_blocks, icl_nhead,
                                        ff_factor, bias_free_ln)

    def forward(self, x: Tensor, y: Tensor, train_size: Tensor, num_columns: Tensor | None = None) -> Tensor:
        if num_columns is None:
            num_columns = torch.full((x.shape[0],), x.shape[2], dtype=torch.int64, device=x.device)
        y = y.clamp(min=0) if self.max_classes > 0 else torch.where(y.isnan(), 0.0, y)
        cells = self.col_embedder(x, y, train_size, num_columns)
        return self.icl_predictor(self.row_interactor(cells, num_columns), y, train_size)
