import torch
import math


# STANDARD REPLACEMENT (entire class): torch.optim.AdamW with lr=peak_lr,
# betas=(b1, b2), eps, weight_decay; optionally fused=True on supported CUDA.
# Move warmup/cosine into a torch LR scheduler, and clip_grad_norm_ into the
# trainer ONCE after accumulation, before optimizer.step(). Old custom optimizer
# checkpoints are not directly compatible with the built-in state_dict format.
class AdamW:
    def __init__(
        self,
        parameters,
        peak_lr=3e-4,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
        weight_decay=0.01,
        cosine=-1,
        total_steps=None,
        warmup=-1,
        grad_clip=-1,
        alpha=None,
    ):
        # Keep older configs using alpha compatible with peak_lr.
        if alpha is not None:
            peak_lr = alpha
        self.parameters = list(parameters)
        self.lr_max = peak_lr
        self.m = [torch.zeros_like(p) for p in self.parameters]
        self.v = [torch.zeros_like(p) for p in self.parameters]
        self.t = 0

        self.eps = eps
        self.b1 = b1
        self.b2 = b2
        self.alpha = peak_lr
        self.weight_decay = weight_decay

        self.cosine = cosine != -1
        self.total_steps = total_steps
        self.warmup_period = 0

        if grad_clip != -1 and grad_clip <= 0:
            raise ValueError("grad_clip must be positive or -1 to disable")
        self.grad_clip = grad_clip

        if self.cosine or warmup != -1:
            if total_steps is None or total_steps <= 0:
                raise ValueError("total_steps must be positive")

        if self.cosine:
            if not 0 <= cosine <= peak_lr:
                raise ValueError("cosine must be a minimum LR between 0 and peak_lr")
            self.lr_min = cosine

        if warmup != -1:
            if not 0 <= warmup < 1:
                raise ValueError("warmup must be a fraction in [0, 1)")
            self.warmup_period = int(warmup * total_steps)

        if self.cosine and self.warmup_period >= total_steps:
            raise ValueError("Cosine decay needs steps remaining after warmup")

    @torch.no_grad()
    def step(self):
        self.t += 1

        if self.t <= self.warmup_period:
            self.alpha = self.lr_max * self.t / self.warmup_period
        elif self.cosine:
            progress = min(
                (self.t - self.warmup_period) / (self.total_steps - self.warmup_period),
                1.0,
            )
            self.alpha = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (
                1 + math.cos(math.pi * progress)
            )
        else:
            self.alpha = self.lr_max

        if self.grad_clip != -1:
            torch.nn.utils.clip_grad_norm_(
                self.parameters, self.grad_clip, error_if_nonfinite=True
            )

        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue

            g = p.grad

            self.m[i] = self.m[i] * self.b1 + (1 - self.b1) * g
            self.v[i] = self.v[i] * self.b2 + (1 - self.b2) * g**2

            m_hat = self.m[i] / (1 - self.b1**self.t)
            v_hat = self.v[i] / (1 - self.b2**self.t)

            p.mul_(1 - self.alpha * self.weight_decay)

            p.sub_(self.alpha * (m_hat / (torch.sqrt(v_hat) + self.eps)))

    def zero_grad(self):
        for p in self.parameters:
            p.grad = None

    def state_dict(self):
        """Save moments and schedule position alongside the model checkpoint."""
        names = (
            "t",
            "alpha",
            "lr_max",
            "b1",
            "b2",
            "eps",
            "weight_decay",
            "cosine",
            "total_steps",
            "warmup_period",
            "grad_clip",
        )
        state = {name: getattr(self, name) for name in names}
        state.update(m=self.m, v=self.v)
        if self.cosine:
            state["lr_min"] = self.lr_min
        return state

    def load_state_dict(self, state):
        for key in ("m", "v"):
            if len(state[key]) != len(self.parameters) or any(
                value.shape != parameter.shape
                for value, parameter in zip(state[key], self.parameters)
            ):
                raise ValueError("Optimizer state does not match model parameters")
        for key, value in state.items():
            if key in ("m", "v"):
                value = [
                    tensor.to(device=p.device, dtype=p.dtype).clone()
                    for tensor, p in zip(value, self.parameters)
                ]
            setattr(self, key, value)
