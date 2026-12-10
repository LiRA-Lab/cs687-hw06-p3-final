"""
The pieces of the transformer of Lecture 2 that both networks of this homework use: multi-head attention, the
feed-forward layer and the pre-normalisation block. Attention takes a boolean mask that is True where a query may
look; the causal mask of the text encoder and the mask of the padding are both of that kind.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def split_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    """(B, N, d) -> (B, heads, N, d / heads): each head gets its own slice of the width."""
    B, N, d = x.shape
    return x.view(B, N, heads, d // heads).transpose(1, 2)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """(B, heads, N, d_k) -> (B, N, heads * d_k): the heads' outputs side by side again."""
    B, h, N, dk = x.shape
    return x.transpose(1, 2).reshape(B, N, h * dk)


class Attention(nn.Module):
    """Multi-head attention with its query, key, value and output matrices.

    Called as self-attention, attention(x, mask=...), the queries, keys and values all come from x. The
    cross-attention of the generator uses the same four matrices, with the keys and values from a second
    sequence whose width is d_kv (Task 4).
    """

    def __init__(self, d: int, heads: int, d_kv: int | None = None):
        super().__init__()
        d_kv = d if d_kv is None else d_kv
        self.heads = heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d_kv, d)
        self.v = nn.Linear(d_kv, d)
        self.o = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        q, k, v = (split_heads(m(x), self.heads) for m in (self.q, self.k, self.v))
        return self.o(merge_heads(F.scaled_dot_product_attention(q, k, v, attn_mask=mask)))


class FeedForward(nn.Module):
    def __init__(self, d: int, ratio: int = 4):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, ratio * d), nn.Linear(ratio * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Block(nn.Module):
    """The transformer block of Lecture 2, normalisation before each layer: x + Attn(LN(x)), then + f(LN(x))."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d), Attention(d, heads)
        self.ln2, self.ff = nn.LayerNorm(d), FeedForward(d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask=mask)
        return x + self.ff(self.ln2(x))


def autocast(device: torch.device):
    """Float16 with PyTorch's mixed precision on a CUDA GPU, which every Colab GPU supports; float32 elsewhere."""
    return torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")
