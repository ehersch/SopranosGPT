from wsgiref import headers

import torch.nn as nn
from einops import rearrange
import torch
from .utils import softmax

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)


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
        B, T, D = data.shape
        q = self.Q(data)
        k = self.K(data)
        v = self.V(data)

        q = rearrange(q, "b t (h d) -> b h t d", h=self.num_heads)
        k = rearrange(k, "b t (h d) -> b h t d", h=self.num_heads)
        v = rearrange(v, "b t (h d) -> b h t d", h=self.num_heads)

        scores = (q @ k.transpose(-2, -1)) / (self.head_dim**0.5)

        mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=data.device), diagonal=1
        )

        scores = scores.masked_fill(mask, float("-inf"))
        weights = softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        out = weights @ v
        out = rearrange(out, "b h t d -> b t (h d)")

        return self.out(out)
