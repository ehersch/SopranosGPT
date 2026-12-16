import torch
from dataclasses import dataclass
import torch.nn as nn
from .layer import Layer
from .embeddings import Embed


@dataclass
class MoEOutput:
    logits: torch.Tensor
    balance_loss: torch.Tensor
    z_loss: torch.Tensor
    selections: list


class SopranosGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        context_len,
        num_layers,
        d,
        num_heads,
        seq_len,
        dropout=0.1,
        mlp_dim=None,
        num_experts=1,
        active_experts=1,
        num_loops=1,
    ):
        super().__init__()
        if type(num_loops) is not int or num_loops < 1:
            raise ValueError("num_loops must be a positive integer")
        self.num_loops = num_loops
        self.effective_depth = num_layers * num_loops

        # NEW EXPERIMENT: specify initialization explicitly (including embeddings and
        # router), rather than assuming nn.Embedding/nn.Linear defaults match an HF LM.
        # This affects early loss; save the chosen policy with the new configuration.
        self.embedding = Embed(vocab_size, d, context_len, dropout)

        # Keep module names/checkpoint keys; forward optionally collects routing stats.
        self.layers = nn.Sequential(
            *[
                Layer(
                    d,
                    num_heads,
                    context_len,
                    dropout,
                    mlp_dim,
                    num_experts,
                    active_experts,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(d, eps=1e-6)
        self.lm_head = nn.Linear(d, vocab_size)

        # Share input/output token weights; count this parameter only once.
        self.lm_head.weight = self.embedding.embedding_layer.weight

    def forward(self, x, valid_mask=None, return_router=False):
        hidden = self.embedding(x)
        if not return_router:
            for loop in range(self.num_loops):
                for layer in self.layers:
                    layer.current_loop = loop
                    hidden = layer(hidden)
            return self.lm_head(self.final_norm(hidden))
        valid = torch.ones_like(x, dtype=torch.bool) if valid_mask is None else valid_mask
        if not valid.any():
            raise ValueError("Batch has no valid targets")
        balances, zs, selections = [], [], []
        for loop in range(self.num_loops):
            for layer in self.layers:
                layer.current_loop = loop
                hidden, balance, z, selected = layer(hidden, valid, return_router=True)
                balances.append(balance); zs.append(z); selections.append(selected)
        return MoEOutput(self.lm_head(self.final_norm(hidden)),
                         torch.stack(balances).mean(), torch.stack(zs).mean(), selections)

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        experts = sum(p.numel() for layer in self.layers if layer.num_experts > 1
                      for p in layer.experts.parameters())
        active = sum(p.numel() for layer in self.layers if layer.num_experts > 1
                     for expert in list(layer.experts)[:layer.active_experts]
                     for p in expert.parameters())
        return {'total': total, 'active_per_token': total - experts + active, 'experts': experts}
