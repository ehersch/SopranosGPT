# TinyStories pretraining curves

Source: [tinystories-20261213-212225-017a1b](https://forge.coreweave.com/wandb/herschethan-stanford-university/sopranosgpt/runs/tgdt0qc9). Exported directly from the W&B API using complete
`scan_history`, without history subsampling or smoothing.

- [Overview](overview.png)
- [Training loss](train_loss.png)
- [Validation BPB](validation_bpb.png)
- [Validation BPB versus tokens](validation_bpb_vs_tokens.png)
- [Learning rate](learning_rate.png)
- [Throughput](train_tokens_per_second.png)
- [Logged GPU memory](gpu_memory_mb.png)
- [Tokens processed](tokens_seen.png)

These are locally rendered exports of logged W&B metrics, rather than dashboard
screenshots. Full history, configuration and final summary are included as JSON.
GPU memory reflects the logged metric, not necessarily total device usage.
Missing requested metrics: none.
