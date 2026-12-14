# Explain how the optimizer works and the progression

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
