# Modified from NVIDIA/structured-data-models (commit 30564cd): sdm/nn/{attention.py, rms_norm.py,
# rope.py, scaling.py, set_transformer.py} and sdm/models/kumo/tabular/block.py.
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. Licensed under the Apache License, Version 2.0.
# Portions of sdm/nn/scaling.py derive from TabICLv2 (BSD 3-Clause). See NOTICE.
"""Attention building blocks of Kumo Tabular, trimmed to inference on CPU.

Kept: pre-norm transformer block (RMSNorm on query and key/value inputs, RMSNorm + GELU MLP),
multi-head attention with a fused qkv projection, per-head RMSNorm on q and k, split-half RoPE,
log-length query scaling (LogScale, GatedLogScale), the induced (set transformer) block.
Dropped: KV cache, chunking, autocast kernels, grouped-query attention, causal masks, gates on
the attention output, dropout.

Attention is computed by hand (scores, softmax, context) instead of
scaled_dot_product_attention, so every step is a hook point. Valid keys are given as a bool
mask (`key_mask`) instead of upstream's `seqused_key_value` lengths, so sizes stay dynamic.
Module and parameter names match upstream, so the checkpoint loads with strict=True.

Per-head tensors use the layout (..., heads, seq, head_dim) / (..., heads, queries, keys),
where ... are the batch dimensions of the call (e.g. (batch,), (batch, cells), (batch, rows)).
"""
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def zeros_shaped(t: Tensor, dtype: torch.dtype | None = None) -> Tensor:
    """Zeros with t's shape, for broadcasting a tensor to a data-dependent shape by adding them.
    Computed from t's values on purpose: the ONNX exporter folds .expand() and torch.zeros_like()
    into constants of the sample's sizes. isnan · 0 is 0 for every value, NaN included."""
    return t.isnan().to(t.dtype if dtype is None else dtype) * 0


class RMSNorm(nn.Module):
    """x / sqrt(mean(x²) + eps) · weight over the last dim, like torch.nn.RMSNorm (eps=None means
    float32 machine epsilon). Written out because opset 17 has no RMSNorm op."""

    def __init__(self, channels: int, eps: float | None = None, elementwise_affine: bool = True):
        super().__init__()
        self.eps = torch.finfo(torch.float32).eps if eps is None else eps
        self.weight = nn.Parameter(torch.ones(channels)) if elementwise_affine else None

    def forward(self, x: Tensor) -> Tensor:
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return x if self.weight is None else x * self.weight


class RotaryEmbedding(nn.Module):
    """Split-half RoPE over the sequence axis: positions 0..S-1, all channels rotated."""

    def __init__(self, channels: int, theta: float = 100_000):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, channels, 2, dtype=torch.float32) / channels))
        self.inv_freq = nn.Parameter(inv_freq, requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:  # (..., S, H, C)
        # positions 0..S-1 counted from the data (not arange(S): the exporter folds that into the sample's S)
        pos = (zeros_shaped(x[..., 0, 0]) + 1).cumsum(dim=-1) - 1  # (..., S)
        freq = pos[..., None] * self.inv_freq  # (..., S, C/2)
        sin, cos = freq.sin()[..., None, :], freq.cos()[..., None, :]  # (..., S, 1, C/2)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class LogScale(nn.Module):
    """Query scale a_h · log(max(n, 1)) for n valid keys (length-aware attention temperature)."""

    def __init__(self, num_heads: int):
        super().__init__()
        self.head_scale = nn.Parameter(torch.zeros(num_heads))

    def factor(self, key_len: Tensor) -> Tensor:
        """key_len broadcastable to the batch dims -> (..., heads, 1, 1)."""
        log_n = key_len.float().clamp(min=1.0).log()
        return log_n[..., None, None, None] * self.head_scale[:, None, None]


class GatedLogScale(LogScale):
    """LogScale times a per-channel gate 1 + tanh(g(q)) computed from the query itself."""

    def __init__(self, channels: int, num_heads: int, hidden_channels: int):
        super().__init__(num_heads)
        self.gate = nn.Sequential(nn.Linear(channels, hidden_channels), nn.GELU(),
                                  nn.Linear(hidden_channels, channels))


class SDPA(nn.Module):
    """Holds the query scaling module (upstream name `sdpa.query_scaling`); the attention math
    itself lives in Attention.forward."""

    def __init__(self, query_scaling: LogScale | None):
        super().__init__()
        self.query_scaling = query_scaling


class Attention(nn.Module):
    """Multi-head attention with a fused qkv projection:
        q = transform_q(x_q W_Q) · scale,  k = transform_k(x_kv W_K),  v = x_kv W_V
        probs = softmax(q kᵀ / √d over the valid keys),  out = (probs v) W_O
    transform = (RoPE, if any) then per-head RMSNorm without weights; scale = LogScale /
    GatedLogScale factor (1 when the block has no query scaling).
    """

    def __init__(self, channels: int, num_heads: int, query_scaling: LogScale | None,
                 rope: RotaryEmbedding | None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.qkv_lin = nn.Linear(channels, 3 * channels)
        # Upstream names: query_transform.0 = the shared RoPE (if any), then the norm.
        head_norm = lambda: RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)  # noqa: E731
        self.query_transform = nn.Sequential(*([rope] if rope is not None else []), head_norm())
        self.key_transform = nn.Sequential(*([rope] if rope is not None else []), head_norm())
        self.has_rope = rope is not None
        self.sdpa = SDPA(query_scaling)
        self.out_lin = nn.Linear(channels, channels)

        self.q_proj = nn.Identity()  # (..., H, Q, d) x_q W_Q
        self.k_proj = nn.Identity()  # (..., H, KV, d) x_kv W_K
        self.v = nn.Identity()  # (..., H, KV, d) x_kv W_V
        self.q_rope = nn.Identity()  # (..., H, Q, d) after RoPE (blocks with RoPE only)
        self.k_rope = nn.Identity()  # (..., H, KV, d)
        self.q_norm = nn.Identity()  # (..., H, Q, d) after the per-head RMSNorm
        self.q_scale = nn.Identity()  # (..., H, 1, 1) a_h · log n (blocks with query scaling only)
        self.q_gate = nn.Identity()  # (..., H, Q, d) 1 + tanh(g(q)) (gated scaling only)
        self.q = nn.Identity()  # (..., H, Q, d) the query that enters q kᵀ
        self.k = nn.Identity()  # (..., H, KV, d) the key that enters q kᵀ
        self.scores = nn.Identity()  # (..., H, Q, KV) q kᵀ / √d, before masking
        self.probs = nn.Identity()  # (..., H, Q, KV) softmax over valid keys, 0 elsewhere
        self.context = nn.Identity()  # (..., H, Q, d) probs v, before out_lin
        self.out = nn.Identity()  # (..., Q, D) the attention output

    def _heads(self, x: Tensor) -> Tensor:  # (..., S, D) -> (..., S, H, d)
        return x.unflatten(-1, (self.num_heads, self.head_dim))

    def forward(self, query: Tensor, key_value: Tensor, key_mask: Tensor | None = None,
                key_len: Tensor | None = None) -> Tensor:
        """query (..., Q, D), key_value (..., KV, D); key_mask bool broadcastable to (..., KV),
        True = valid key; key_len (number of valid keys) broadcastable to the batch dims, only
        used by the query scaling."""
        D = query.shape[-1]
        w_q, w_kv = self.qkv_lin.weight.split([D, 2 * D])
        b_q, b_kv = self.qkv_lin.bias.split([D, 2 * D])
        t = lambda x: x.transpose(-3, -2)  # (..., S, H, d) <-> (..., H, S, d)  # noqa: E731
        q = self.q_proj(t(self._heads(F.linear(query, w_q, b_q))))
        k, v = (t(self._heads(x)) for x in F.linear(key_value, w_kv, b_kv).chunk(2, dim=-1))
        k, v = self.k_proj(k), self.v(v)

        if self.has_rope:  # RoPE runs on (..., S, H, d): positions along S
            rope = self.query_transform[0]
            q, k = self.q_rope(t(rope(t(q)))), self.k_rope(t(rope(t(k))))
        q_normed = self.q_norm(self.query_transform[-1](q))  # the norm acts on d only
        k = self.k(self.key_transform[-1](k))

        q = q_normed
        scaling = self.sdpa.query_scaling
        if scaling is not None:
            q = q * self.q_scale(scaling.factor(key_len) + zeros_shaped(q[..., :1, :1]))
            if isinstance(scaling, GatedLogScale):  # the gate reads the unscaled query
                q = q * self.q_gate(1 + scaling.gate(q_normed).tanh())
        q = self.q(q)

        scores = self.scores(q @ k.transpose(-2, -1) / math.sqrt(self.head_dim))
        if key_mask is not None:
            scores = scores.masked_fill(~key_mask[..., None, None, :], -torch.inf)
        probs = self.probs(scores.softmax(dim=-1))
        context = self.context(probs @ v)
        return self.out(self.out_lin(t(context).flatten(-2)))


class TransformerBlock(nn.Module):
    """Kumo Tabular's pre-norm block (upstream KumoTabularTransformerBlock):
        h = query + Attn(query_norm(query), key_value_norm(key_value))
        out = h + MLP(h),  MLP = RMSNorm -> Linear(D, 2D) -> GELU -> Linear(2D, D)
    """

    def __init__(self, channels: int, num_heads: int, query_scaling: LogScale | None,
                 rope: RotaryEmbedding | None = None):
        super().__init__()
        self.query_norm = RMSNorm(channels)
        self.key_value_norm = RMSNorm(channels)
        self.attn = Attention(channels, num_heads, query_scaling, rope)
        self.mlp = nn.Sequential(RMSNorm(channels), nn.Linear(channels, 2 * channels), nn.GELU(),
                                 nn.Linear(2 * channels, channels))

        self.input = nn.Identity()  # (..., Q, D) the block's input (residual stream)
        self.query_in = nn.Identity()  # (..., Q, D) query_norm(query)
        self.key_value_in = nn.Identity()  # (..., KV, D) key_value_norm(key_value)
        self.attn_residual = nn.Identity()  # (..., Q, D) query + attention output
        self.mlp_norm = nn.Identity()  # (..., Q, D) RMSNorm(h)
        self.mlp_hidden = nn.Identity()  # (..., Q, 2D) after GELU
        self.mlp_out = nn.Identity()  # (..., Q, D) the MLP output
        self.output = nn.Identity()  # (..., Q, D) h + MLP(h)

    def forward(self, query: Tensor, key_value: Tensor, key_mask: Tensor | None = None,
                key_len: Tensor | None = None) -> Tensor:
        query = self.input(query)
        a = self.attn(self.query_in(self.query_norm(query)), self.key_value_in(self.key_value_norm(key_value)),
                      key_mask, key_len)
        h = self.attn_residual(query + a)
        m = self.mlp_norm(self.mlp[0](h))
        m = self.mlp_hidden(self.mlp[2](self.mlp[1](m)))
        m = self.mlp_out(self.mlp[3](m))
        return self.output(h + m)


class InducedTransformerBlock(nn.Module):
    """Set-transformer induced attention over one axis:
        H = inducing_block(I, key_value)   (M learned points attend to the valid key/value items)
        out = output_block(query, H)       (every query item attends to the M updated points)
    """

    def __init__(self, channels: int, num_inducing_points: int, inducing_block: TransformerBlock,
                 output_block: TransformerBlock):
        super().__init__()
        self.inducing_block = inducing_block
        self.output_block = output_block
        self.inducing_points = nn.Parameter(torch.zeros(num_inducing_points, channels))

    def forward(self, query: Tensor, key_value: Tensor, key_mask: Tensor | None = None,
                key_len: Tensor | None = None) -> Tensor:
        """query (..., Q, D), key_value (..., KV, D), key_mask broadcastable to (..., KV)."""
        points = self.inducing_points + zeros_shaped(key_value[..., :1, :1])  # (..., M, D)
        induced = self.inducing_block(points, key_value, key_mask, key_len)  # (..., M, D)
        return self.output_block(query, induced)
