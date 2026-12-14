import torch
import torch.nn as nn


# STANDARD REPLACEMENT: F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1)).
# Match reduction and ignore_index; shift next-token labels exactly once.
class CrossEntropyLoss(nn.Module):
    def forward(self, logits, targets):
        logits = logits - logits.max(dim=-1, keepdims=True).values

        log_sum_exp = torch.log(torch.exp(logits).sum(dim=-1, keepdim=True))
        log_probs = logits - log_sum_exp

        correct_log_probs = log_probs.gather(
            dim=-1, index=targets.unsqueeze(-1)
        ).squeeze(-1)

        return -correct_log_probs.mean()
