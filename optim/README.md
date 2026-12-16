# Custom AdamW

AdamW updates each parameter `p` in two parts:

```python
p.mul_(1 - self.alpha * self.weight_decay)
p.sub_(self.alpha * (m_hat / (torch.sqrt(v_hat) + self.eps)))
```

The first line applies decoupled weight decay: it slightly shrinks the parameter
toward zero, independently of the gradient calculation. Here, `alpha` is the
learning rate and `weight_decay` controls the amount of shrinkage.

The second line subtracts Adam's adjusted gradient. `m_hat` is the bias-corrected
moving average of gradients, and `v_hat` is the bias-corrected moving average of
squared gradients. Dividing by `sqrt(v_hat) + eps` adapts the update size for each
parameter element; `eps` keeps the denominator from becoming zero.

The trailing underscore in `mul_` and `sub_` means the operations modify the
parameter tensor in place. The optimizer's `@torch.no_grad()` decorator prevents
these updates from being tracked for backpropagation.


## Scheduling, clipping and state

`adamw.py` accepts `peak_lr` (`alpha` is a legacy alias), betas, epsilon and
weight decay. `warmup` is a fraction of `total_steps`; `cosine` is the minimum
learning rate, with `-1` disabling decay. Warmup/decay require a positive update
count. Call `step()` once per optimizer update after gradient accumulation.

If enabled, `grad_clip` clips the global parameter gradient norm before updates;
`-1` disables clipping. Parameters with no gradient are skipped. `zero_grad()`
sets gradients to `None`. `state_dict()` preserves moments and schedule position;
`load_state_dict()` checks moment shapes and moves tensors to parameter devices.
This state format differs from `torch.optim.AdamW`.

Pretraining uses this optimizer; consult each trainer for its optimizer choice
and resolved settings. See [training configuration](../docs/configuration.md)
and `tests/test_adamw.py` for schedule and update checks.
