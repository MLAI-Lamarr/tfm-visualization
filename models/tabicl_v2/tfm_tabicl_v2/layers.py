# Modified from soda-inria/tabicl 2.2.0: src/tabicl/_model/{layers.py, attention.py, ssmax.py, rope.py,
# encoders.py}. Copyright (c) 2025, Soda team @ Inria. BSD 3-Clause License. rope.py is copied upstream
# from lucidrains/rotary-embedding-torch, Copyright (c) 2021 Phil Wang, MIT License. See NOTICE.
"""Attention building blocks of TabICLv2, trimmed to inference on CPU.

Kept: the pre-norm transformer block (LayerNorm, GELU MLP; upstream MultiheadAttentionBlock, a
subclass of nn.TransformerEncoderLayer), multi-head attention with a packed in-projection, the
query-aware scalable softmax "qassmax-mlp-elementwise" (QASSMaxMLP), split-half (non-interleaved)
RoPE, the induced self-attention block (ISAB) of the set transformer.
Dropped: KV cache, flash attention, the InferenceManager's batching/offloading, other SSMax
variants, interleaved RoPE (TabICLv1), the -100 skip value (only the CLS placeholders carry it
upstream; they are not computed here), post-norm, dropout.

Attention is computed by hand (scores, softmax, context) instead of scaled_dot_product_attention,
so every step is a hook point. Valid keys are a bool mask (`key_mask`) instead of slicing
`[:train_size]`, and the SSMax length n is a tensor (`key_len`), so sizes stay dynamic.
Module and parameter names match upstream, so the checkpoints load with strict=True.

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


class OneHotAndLinear(nn.Linear):
    """Linear(one_hot(y, num_classes)): a class embedding stored as a Linear (weight (D, classes))."""

    def __init__(self, num_classes: int, embed_dim: int):
        super().__init__(num_classes, embed_dim)
        self.num_classes = num_classes

    def forward(self, y: Tensor) -> Tensor:
        # one_hot by comparison (not F.one_hot: its class count would be folded at export)
        classes = torch.arange(self.num_classes, device=y.device, dtype=y.dtype)
        return F.linear((y[..., None] == classes).to(self.weight.dtype), self.weight, self.bias)


class RotaryEmbedding(nn.Module):
    """Split-half RoPE (upstream rope_interleaved=False) along the sequence axis of (..., S, d):
    positions 0..S-1, all d channels rotated: [x₁ cos − x₂ sin, x₂ cos + x₁ sin]."""

    def __init__(self, dim: int, theta: float = 100_000):
        super().__init__()
        self.freqs = nn.Parameter(1.0 / theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim),
                                  requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:  # (..., S, d)
        # positions counted from the data (not arange(S): the exporter folds that into the sample's S)
        pos = (zeros_shaped(x[..., 0]) + 1).cumsum(dim=-1) - 1  # (..., S)
        freq = pos[..., None] * self.freqs  # (..., S, d/2)
        cos, sin = freq.cos(), freq.sin()
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class QASSMaxMLP(nn.Module):
    """Query-aware scalable softmax, elementwise: q̃ = q · base(log n) · (1 + tanh(query_mlp(q))),
    base: log n -> (heads · head_dim) per channel, query_mlp: head_dim -> head_dim (shared by heads).
    n = the number of keys, here a tensor."""

    def __init__(self, num_heads: int, head_dim: int, n_hidden: int = 64):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.base_mlp = nn.Sequential(nn.Linear(1, n_hidden), nn.GELU(), nn.Linear(n_hidden, num_heads * head_dim))
        self.query_mlp = nn.Sequential(nn.Linear(head_dim, n_hidden), nn.GELU(), nn.Linear(n_hidden, head_dim))

    def base(self, key_len: Tensor) -> Tensor:
        """key_len (int64 scalar) -> (heads, 1, head_dim)."""
        log_n = key_len.float().clamp(min=1.0).log().reshape(1, 1)
        return self.base_mlp(log_n).view(self.num_heads, 1, self.head_dim)

    def modulation(self, q: Tensor) -> Tensor:
        return 1 + torch.tanh(self.query_mlp(q))


class MultiheadAttention(nn.Module):
    """Upstream MultiheadAttention (an nn.MultiheadAttention with batch_first) by hand:
        q = x_q W_Q + b_Q, k = x_kv W_K + b_K, v = x_kv W_V + b_V   (split into heads)
        RoPE on q and k (row interaction only), q̃ = QASSMax(q) (column inducing step and ICL only)
        probs = softmax(q̃ kᵀ / √d over the valid keys),  out = (probs v) W_O + b_O
    """

    def __init__(self, embed_dim: int, num_heads: int, ssmax: bool):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.ssmax_layer = QASSMaxMLP(num_heads, self.head_dim) if ssmax else None

        self.q_proj = nn.Identity()  # (..., H, Q, d) x_q W_Q + b_Q
        self.k_proj = nn.Identity()  # (..., H, KV, d) x_kv W_K + b_K
        self.v = nn.Identity()  # (..., H, KV, d) x_kv W_V + b_V
        self.q_base = nn.Identity()  # (..., H, 1, d) base(log n) (SSMax blocks only)
        self.q_mod = nn.Identity()  # (..., H, Q, d) 1 + tanh(query_mlp(q)) (SSMax blocks only)
        self.q = nn.Identity()  # (..., H, Q, d) the query that enters q kᵀ (after RoPE / SSMax)
        self.k = nn.Identity()  # (..., H, KV, d) the key that enters q kᵀ (after RoPE)
        self.scores = nn.Identity()  # (..., H, Q, KV) q kᵀ / √d, before masking
        self.probs = nn.Identity()  # (..., H, Q, KV) softmax over the valid keys, 0 elsewhere
        self.context = nn.Identity()  # (..., H, Q, d) probs v, before out_proj
        self.out = nn.Identity()  # (..., Q, D) the attention output

    def _heads(self, x: Tensor) -> Tensor:  # (..., S, D) -> (..., H, S, d)
        return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-3, -2)

    def forward(self, query: Tensor, key_value: Tensor, key_mask: Tensor | None = None,
                key_len: Tensor | None = None, rope: RotaryEmbedding | None = None) -> Tensor:
        """query (..., Q, D), key_value (..., KV, D); key_mask bool broadcastable to (..., KV), True =
        valid key; key_len int64 scalar, the SSMax length n (upstream: the number of keys)."""
        w_q, w_k, w_v = self.in_proj_weight.chunk(3)
        b_q, b_k, b_v = self.in_proj_bias.chunk(3)
        q = self.q_proj(self._heads(F.linear(query, w_q, b_q)))
        k = self.k_proj(self._heads(F.linear(key_value, w_k, b_k)))
        v = self.v(self._heads(F.linear(key_value, w_v, b_v)))
        if rope is not None:
            q, k = rope(q), rope(k)
        if self.ssmax_layer is not None:
            base = self.q_base(self.ssmax_layer.base(key_len) + zeros_shaped(q[..., :1, :]))
            q = q * (base * self.q_mod(self.ssmax_layer.modulation(q)))
        q, k = self.q(q), self.k(k)

        scores = self.scores(q @ k.transpose(-2, -1) / math.sqrt(self.head_dim))
        if key_mask is not None:
            scores = scores.masked_fill(~key_mask[..., None, None, :], -torch.inf)
        probs = self.probs(scores.softmax(dim=-1))
        context = self.context(probs @ v)
        return self.out(self.out_proj(context.transpose(-3, -2).flatten(-2)))


class MultiheadAttentionBlock(nn.Module):
    """Upstream MultiheadAttentionBlock with norm_first=True (pre-norm):
        h = q + Attn(norm1(q), norm1(kv))
        out = h + linear2(GELU(linear1(norm2(h))))
    """

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, bias_free_ln: bool, ssmax: bool = False):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model, bias=not bias_free_ln)
        self.norm2 = nn.LayerNorm(d_model, bias=not bias_free_ln)
        self.attn = MultiheadAttention(d_model, nhead, ssmax)

        self.input = nn.Identity()  # (..., Q, D) the block's input (residual stream)
        self.query_in = nn.Identity()  # (..., Q, D) norm1(q)
        self.key_value_in = nn.Identity()  # (..., KV, D) norm1(kv)
        self.attn_residual = nn.Identity()  # (..., Q, D) q + attention output
        self.mlp_norm = nn.Identity()  # (..., Q, D) norm2(h)
        self.mlp_hidden = nn.Identity()  # (..., Q, F) after GELU
        self.mlp_out = nn.Identity()  # (..., Q, D) the MLP output
        self.output = nn.Identity()  # (..., Q, D) h + MLP

    def forward(self, query: Tensor, key_value: Tensor, key_mask: Tensor | None = None,
                key_len: Tensor | None = None, rope: RotaryEmbedding | None = None) -> Tensor:
        query = self.input(query)
        a = self.attn(self.query_in(self.norm1(query)), self.key_value_in(self.norm1(key_value)),
                      key_mask, key_len, rope)
        h = self.attn_residual(query + a)
        m = self.mlp_hidden(F.gelu(self.linear1(self.mlp_norm(self.norm2(h)))))
        return self.output(h + self.mlp_out(self.linear2(m)))


class InducedSelfAttentionBlock(nn.Module):
    """Set-transformer ISAB over one axis (upstream InducedSelfAttentionBlock):
        H = multihead_attn1(I, x over the valid keys)   M learned points attend to the train items (SSMax)
        out = multihead_attn2(x, H)                     every item attends to the M updated points
    """

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, num_inds: int, bias_free_ln: bool):
        super().__init__()
        self.multihead_attn1 = MultiheadAttentionBlock(d_model, nhead, dim_feedforward, bias_free_ln, ssmax=True)
        self.multihead_attn2 = MultiheadAttentionBlock(d_model, nhead, dim_feedforward, bias_free_ln)
        self.ind_vectors = nn.Parameter(torch.empty(num_inds, d_model))

        self.input = nn.Identity()  # (..., T, D)
        self.induced = nn.Identity()  # (..., M, D) the updated inducing points H
        self.output = nn.Identity()  # (..., T, D)

    def forward(self, x: Tensor, key_mask: Tensor, key_len: Tensor) -> Tensor:
        """x (..., T, D); key_mask (T,) bool, True = train item; key_len int64 scalar (train items)."""
        x = self.input(x)
        points = self.ind_vectors + zeros_shaped(x[..., :1, :1])  # (..., M, D)
        induced = self.induced(self.multihead_attn1(points, x, key_mask, key_len))
        return self.output(self.multihead_attn2(x, induced))
