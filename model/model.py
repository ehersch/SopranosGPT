import torch
import torch.nn as nn
from .layer import Layer
from .embeddings import Embed
from .utils import RMSNorm


class SopranosGPT(nn.Module):
    def __init__(self, vocab_size, context_len, num_layers, d, num_heads, seq_len, dropout=0.1, mlp_dim=None):
        super().__init__()

        self.embedding = Embed(vocab_size, d, context_len, dropout)

        self.layers = nn.Sequential(
            *[Layer(d, num_heads, context_len, dropout, mlp_dim) for _ in range(num_layers)]
        )
        self.final_norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab_size)

        # Share input/output token weights; count this parameter only once.
        self.lm_head.weight = self.embedding.embedding_layer.weight

    def forward(self, x):
        input_x = self.embedding(x)
        x = self.layers(input_x)
        return self.lm_head(self.final_norm(x))
