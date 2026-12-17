# Bounded five-domain looped MoE results

The run stopped at its cooperative time limit after **39,877,120 training tokens**
and **1,217 optimizer updates** (79.75% of the requested 50M tokens). It saved
checkpoints and did not automatically continue. The model has 84,386,432 unique
parameters, 8 shared layers repeated 3 times, and 16 experts/top-4.

[W&B run](https://forge.coreweave.com/wandb/herschethan-stanford-university/expertogenesis/runs/lku5qgwv) ·
[Modal app](https://modal.com/apps/flappy/main/ap-0FDFUhaowYcMF1pjfC1TMR)

## Figures

- [Learning curves by domain](learning_curves.png)
- [Routing by domain and effective depth](experiments/routing.png)
- [Routing changes from initialization](experiments/routing_change.png)
- [Expert overlap across loops](loop_overlap.png)
- [Probe gradient norms](experiments/gradient_norm.png)
- [Relative gradient norms](experiments/relative_gradient_norm.png)
- [Expert output activations](experiments/output_rms.png)
- [Gated activations](experiments/gated_output_rms.png)
- [Selected gate weights](experiments/selected_gate_mean.png)
- [Probe and gradient trajectories](experiments/trajectories.png)

![Learning curves](learning_curves.png)

## Measurements and limits

Best and final overall validation BPB: **1.77494**. The final logged minibatch
training loss is 4.66555 nats/token; this is not an epoch mean. Probe samples use
eight fixed reserved documents per domain, 128 target tokens each, with document
hashes recorded in `experiments/protocol.json`. Validation uses 16,384 target
tokens per domain and differs from these document probes.

The validation-wide mean fraction of experts retained from the previous loop is
**67.56%** for loop 2 versus 1 and **81.24%** for loop 3 versus 2. The independent
uniform top-4-of-16 baseline is 25%. High overlap describes routing reuse and
alone does not establish collapse or beneficial computation. Effective depths
0–7, 8–15, and 16–23 correspond to the three passes through shared layers.

**No expert-removal ablations were collected:** the time limit stopped this run
before full completion. Missing ablation metrics are null, not measured zero.
Routing differences alone do not establish domain-specific functional expertise.
No test evaluation or matched unlooped comparison was performed for this report.

Local exports include config, progress, metrics, routing, probe protocol and raw
measurements. Model weights remain in Modal Volume `sopranosgpt-training` under
`expertogenesis/routing-50m-20261216-044547/pilot/{best,last}.pt`.

Rebuild from the repository root without GPU compute:

```sh
uv run --extra study python -m moe_model.experiments.plot results/routing-50m-20261216-044547/experiments
uv run --extra study python results/routing-50m-20261216-044547/plot_run.py
```

[Next experiments and budget-aware priorities](../../docs/next-experiments.md)
cover candidate expert-removal tests, checkpoint continuation and controlled
looping comparisons.
