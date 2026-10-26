# Modified from automl/TabPFN (tabpfn_v1 branch): tabpfn/transformer.py, tabpfn/layer.py.
# Copyright 2022 The University of Freiburg. Licensed under the Apache License, Version 2.0.
# layer_weights port the task_info logic of is_one_layer_enough (MIT). See NOTICE.
"""TabPFN v1 forward pass, trimmed to what the released checkpoint uses.

Kept: post-norm encoder layers, GELU, efficient eval masking (every row attends only to
train rows). Dropped: style/global tokens, pre-norm, full/D_q masks, recompute, input
normalization, positional encoders.

Module and parameter names match the original, so the checkpoint loads with strict=True.
Intermediates are exposed through named nn.Identity hook points:
    embedding
    transformer_encoder.layers.N.{input, attn_q, attn_k, attn_v, attn_scores, attn_probs, attn_context,
                                  attn_out, attn_residual, attn_norm_mean, attn_norm_std, attn_normalized,
                                  post_attn, mlp_out, mlp_residual, mlp_norm_mean, mlp_norm_std,
                                  mlp_normalized, output}
"""
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Columns of layer_weights, in order (is_one_layer_enough's task_info keys).
WEIGHT_COLUMNS = ("w_attn_on_support", "w_attn_on_query", "w_ffn_on_support", "w_ffn_on_query")


def train_row_mask(rows: int, train_size: Tensor, device) -> Tensor:
    """(rows,) bool, True for rows < train_size. Built from a tensor so the split stays dynamic."""
    return torch.arange(rows, device=device) < train_size


class TransformerEncoderLayer(nn.Module):
    """Post-norm encoder layer:
        a = attn(x);  h = norm1(x + w_attn * a);  m = mlp(h);  out = norm2(h + w_ffn * m)
    with w chosen per row (train rows: *_on_support, test rows: *_on_query). The LayerNorms'
    mean, std and normalized values are hook points too; they are computed next to the norm,
    which itself stays the original op.
    """

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, layer_norm_eps: float = 1e-5):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.self_attn = nn.MultiheadAttention(d_model, nhead)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)

        self.input = nn.Identity()  # (rows, batch, d) the layer's input
        self.attn_q = nn.Identity()  # (batch, heads, rows, head_dim)
        self.attn_k = nn.Identity()  # (batch, heads, rows, head_dim)
        self.attn_v = nn.Identity()  # (batch, heads, rows, head_dim)
        self.attn_scores = nn.Identity()  # (batch, heads, rows, rows) q·kᵀ/√head_dim, before masking
        self.attn_probs = nn.Identity()  # (batch, heads, rows, rows) softmax over train-row keys
        self.attn_context = nn.Identity()  # (batch, heads, rows, head_dim) probs·v, before out_proj
        self.attn_out = nn.Identity()  # (rows, batch, d) attention output before the weight
        self.attn_residual = nn.Identity()  # (rows, batch, d) x + w * attn_out, before norm1
        self.attn_norm_mean = nn.Identity()  # (rows, batch, 1) mean of attn_residual over d
        self.attn_norm_std = nn.Identity()  # (rows, batch, 1) sqrt(var + eps) of attn_residual over d
        self.attn_normalized = nn.Identity()  # (rows, batch, d) (attn_residual - mean) / std
        self.post_attn = nn.Identity()  # (rows, batch, d) after norm1: normalized * gamma + beta
        self.mlp_out = nn.Identity()  # (rows, batch, d) MLP output before the weight
        self.mlp_residual = nn.Identity()  # (rows, batch, d) h + w * mlp_out, before norm2
        self.mlp_norm_mean = nn.Identity()  # (rows, batch, 1)
        self.mlp_norm_std = nn.Identity()  # (rows, batch, 1)
        self.mlp_normalized = nn.Identity()  # (rows, batch, d)
        self.output = nn.Identity()  # (rows, batch, d) after norm2

    def attention(self, src: Tensor, is_train: Tensor) -> Tensor:
        rows, batch, d = src.shape
        head_dim = self.head_dim
        q, k, v = F.linear(src, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias).chunk(3, dim=-1)
        # (rows, batch, d) -> (batch, heads, rows, head_dim)
        q, k, v = (t.reshape(rows, batch, self.nhead, head_dim).permute(1, 2, 0, 3) for t in (q, k, v))
        q, k, v = self.attn_q(q), self.attn_k(k), self.attn_v(v)
        scores = self.attn_scores(q @ k.transpose(-1, -2) / math.sqrt(head_dim))
        scores = scores.masked_fill(~is_train, float("-inf"))  # keys must be train rows
        probs = self.attn_probs(scores.softmax(dim=-1))
        ctx = self.attn_context(probs @ v).permute(2, 0, 1, 3).reshape(rows, batch, d)
        return self.self_attn.out_proj(ctx)

    def add_norm(self, norm: nn.LayerNorm, residual: Tensor, prefix: str) -> Tensor:
        """norm(residual), with its steps exposed through the <prefix>_{residual, norm_mean,
        norm_std, normalized} hook points. The result is norm's own output, so the forward pass is
        unchanged; the steps only feed the hooks."""
        residual = getattr(self, f"{prefix}_residual")(residual)
        mean = getattr(self, f"{prefix}_norm_mean")(residual.mean(-1, keepdim=True))
        var = (residual - mean).pow(2).mean(-1, keepdim=True)
        std = getattr(self, f"{prefix}_norm_std")(torch.sqrt(var + norm.eps))
        getattr(self, f"{prefix}_normalized")((residual - mean) / std)
        return norm(residual)

    def forward(self, src: Tensor, train_size: Tensor, weights: Tensor) -> Tensor:
        src = self.input(src)
        is_train = train_row_mask(src.shape[0], train_size, src.device)
        row_is_train = is_train[:, None, None]

        a = self.attn_out(self.attention(src, is_train))
        h = self.post_attn(self.add_norm(self.norm1, src + a * torch.where(row_is_train, weights[0], weights[1]),
                                         "attn"))

        m = self.mlp_out(self.linear2(F.gelu(self.linear1(h))))
        return self.output(self.add_norm(self.norm2, h + m * torch.where(row_is_train, weights[2], weights[3]),
                                         "mlp"))


class TransformerEncoderDiffInit(nn.Module):
    def __init__(self, layer_creator, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([layer_creator() for _ in range(num_layers)])

    def forward(self, src: Tensor, train_size: Tensor, layer_weights: Tensor) -> Tensor:
        output = src
        for l, mod in enumerate(self.layers):
            output = mod(output, train_size, layer_weights[l])
        return output


class TransformerModel(nn.Module):
    def __init__(self, num_features: int, n_out: int, ninp: int, nhead: int, nhid: int, nlayers: int):
        super().__init__()
        self.transformer_encoder = TransformerEncoderDiffInit(
            lambda: TransformerEncoderLayer(ninp, nhead, nhid), nlayers
        )
        self.encoder = nn.Linear(num_features, ninp)
        self.y_encoder = nn.Linear(1, ninp)
        self.decoder = nn.Sequential(nn.Linear(ninp, nhid), nn.GELU(), nn.Linear(nhid, n_out))
        self.embedding = nn.Identity()  # (rows, batch, d) input to layer 0
        self.nlayers = nlayers

    def default_layer_weights(self) -> Tensor:
        return torch.ones(self.nlayers, len(WEIGHT_COLUMNS))

    def forward(self, x: Tensor, y: Tensor, train_size: Tensor, layer_weights: Tensor | None = None) -> Tensor:
        """
        x: (rows, batch, num_features), preprocessed, train rows first, zero-padded
        y: (rows, batch) class indices as float (test rows are ignored)
        train_size: int64 scalar tensor
        layer_weights: (nlayers, 4), columns as WEIGHT_COLUMNS; all ones = original model
        Returns decoder logits for all rows, (rows, batch, n_out). Test rows are [train_size:].
        """
        if layer_weights is None:
            layer_weights = self.default_layer_weights().to(x.device)
        x_src = self.encoder(torch.nan_to_num(x, nan=0.0))
        y_src = self.y_encoder(y.unsqueeze(-1))
        # Train rows get x + y embeddings, test rows only x.
        row_is_train = train_row_mask(x.shape[0], train_size, x.device)[:, None, None]
        src = self.embedding(torch.where(row_is_train, x_src + y_src, x_src))

        output = self.transformer_encoder(src, train_size, layer_weights)
        return self.decoder(output)
