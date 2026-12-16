# Sopranos response-only SFT

`training/sft.py` trains the existing dense model from the best Sopranos CPT
checkpoint on the prepared dialogue examples. It never reads the test split.

```sh
OMP_NUM_THREADS=4 uv run python -m training.sft --config configs/sft.json
```

Defaults: at most three epochs, LR 1e-5, batch size 4, AdamW betas (0.9,0.95),
weight decay 0.1, global gradient clipping 1.0, seed 42, constant LR. CUDA uses
BF16 autocast if supported; CPU and MPS use FP32. Set `--device cpu` to override.
Gradient accumulation is token-weighted and configurable.

The dataset manifest must match the original 4,096-token tokenizer. Examples are
right-padded and predictions/labels shifted once; only response/end-marker tokens
contribute to the loss. Validation loss, BPB and next-token accuracy likewise
measure supervised responses **including the end marker**, not whole transcripts.
These metrics are not directly comparable to CPT validation BPB.

Outputs in `checkpoints/sopranos_sft/`:

- `best.pt`: lowest observed response validation loss, including the initialization baseline.
- `last.pt`: end of the last completed epoch.
- `metrics.jsonl`: baseline, training and per-epoch validation measurements.
- `training_config.json`: resolved configuration and paths.

Checkpoints include model/optimizer state, architecture, tokenizer hash, dataset
manifest and progress. Exact interrupted-training resume is not exposed by this
script. An existing checkpoint directory is rejected to avoid overwriting a run;
choose a fresh `paths.checkpoint` for another experiment. Early stopping uses
validation response loss and the configured patience/min_delta.

After training, use the same dataset prompt template:

```sh
OMP_NUM_THREADS=4 uv run python -m generation.inference \
  $'Continue the dialogue with one reply.\nDialogue:\n- How are you?\nReply:\n' \
  --config configs/sft.json \
  --checkpoint checkpoints/sopranos_sft/best.pt \
  --max-new-tokens 100 --temperature 0.6 --seed 42
```

The SFT config sets `inference.stop_text` to the response delimiter. The
inference CLI stops on its token sequence and hides the delimiter in displayed
output. It is encoded with the existing vocabulary, not a new special token.

No full training run is launched by creating or testing this script.
