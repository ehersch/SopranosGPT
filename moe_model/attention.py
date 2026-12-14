"""Causal multi-head attention using PyTorch scaled dot-product attention."""

import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class Attention(nn.Module):
    def __init__(self, d, num_heads, seq_len, dropout=0.1):
        super().__init__()
        assert d % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d // num_heads
        self.Q = nn.Linear(d, d)
        self.K = nn.Linear(d, d)
        self.V = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, data):
        q = rearrange(self.Q(data), "b t (h d) -> b h t d", h=self.num_heads)
        k = rearrange(self.K(data), "b t (h d) -> b h t d", h=self.num_heads)
        v = rearrange(self.V(data), "b t (h d) -> b h t d", h=self.num_heads)
        # SDPA applies dropout whenever dropout_p is nonzero, including in eval.
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
        )
        return self.out(rearrange(out, "b h t d -> b t (h d)"))
