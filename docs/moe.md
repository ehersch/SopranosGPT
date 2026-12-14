# Configuring MoE training

The importable implementation is now `moe_model/` (renamed from `moe-model/`).
The shared model builder selects it when `model.num_experts > 1`; otherwise it
uses the existing dense model. Both expert settings are passed to every layer.
The training, checkpoint export, inference and CPT loaders share this builder.

Add to the model section:

```json
"num_experts": 4,
"active_experts": 2
```

`configs/tinystories_moe.json` is a separate example with these settings. The
existing dense configs remain unchanged. The loader validates positive integer
expert counts, `1 <= active_experts <= num_experts`, and divisibility of
`mlp_dim` by `num_experts`.

In this implementation, **mlp_dim is divided among experts**. With mlp_dim 1024
and four experts, each expert is a 256 → 256 → 256 MLP for d=256. Top-2 routing
activates two experts per token, and combines outputs with their unnormalized
selected softmax probabilities. This differs from a design where each expert
has a full 1024-wide hidden layer.

## Local training

```sh
uv run --extra pretrain python -m training.pretrain --config configs/tinystories_moe.json
```

Weights go to a separate `checkpoints/tinystories_moe/` directory by default.
The tokenizer can be shared with dense runs at the same vocabulary size, using
the exact same saved mapping. MoE routing settings are exported in checkpoint
architecture metadata; loading with a different expert count or top-k setting
is rejected. The existing dense checkpoint cannot be loaded directly as MoE;
that would require an explicit conversion/upcycling procedure.

## Modal

In `configs/modal_pretrain.json` (full training) or `configs/modal_smoke.json`
(smoke test), set:

```json
"training_config": "configs/tinystories_moe.json"
```

Then use the normal launcher:

```sh
./scripts/run_full_pretrain.sh
# or, for a short smoke test:
uv run --extra pretrain --extra cloud modal run --profile flappy cloud/smoke.py
```

Both Modal images include `moe_model/` and the selected configuration. The
selector defaults to `configs/tinystories.json`, so creating the example config
does not change dense launches or the already-running training job. No cloud
job is launched by editing these files.

This change wires configuration and checkpoint compatibility only. Load-balancing
regularization and expert-usage monitoring are not implemented; the current
router is trained through the language-model objective.
