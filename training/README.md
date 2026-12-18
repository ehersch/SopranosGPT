# Training entrypoints

Run modules from the repository root, with paths resolved through their configs.

| Module | Stage | Guide |
| --- | --- | --- |
| `training.pretrain` | TinyStories from scratch; CPU preparation and cached tokens | [TinyStories](../docs/tinystories.md) |
| `training.cpt` | Continue dense pretrained weights on Sopranos transcripts | [CPT](../results/cpt/README.md) |
| `training.sft` | Train on response-only dialogue labels from CPT initialization | [SFT](../docs/sft.md) |
| `training.tracking` | Shared metric logging and W&B support | [Modal pretraining](../docs/modal-pretrain.md) |

Reuse the pretrained tokenizer for CPT and SFT. Checkpoints and metrics differ
between trainers; a weights-only CPT checkpoint does not restore optimizer state.
SFT refuses an existing output directory, so use a fresh path for another run.
Routing and MoE research lives in [LoopedMoE](https://github.com/ehersch/LoopedMoE).

[Learning curves and reproduction commands](../results/README.md) document the
completed local runs and the differences between their metrics.
