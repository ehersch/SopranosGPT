import torch
import torch.nn as nn
from .attention import Attention
from .utils import RMSNorm


class Layer(nn.Module):
    def __init__(self, d, num_heads, seq_len, dropout=0.1, mlp_dim=None):
        super().__init__()

        self.layer_norm_1 = RMSNorm(d)
        self.attention = Attention(d, num_heads, seq_len, dropout)
        self.layer_norm_2 = RMSNorm(d)

        mlp_dim = mlp_dim if mlp_dim is not None else 4 * d
        self.mlp = nn.Sequential(nn.Linear(d, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, d))

        self.attn_dropout = nn.Dropout(dropout)
        self.mlp_dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.attn_dropout(self.attention(self.layer_norm_1(x)))
        x = x + self.mlp_dropout(self.mlp(self.layer_norm_2(x)))
        return x
