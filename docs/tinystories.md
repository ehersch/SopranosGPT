# TinyStories pretraining from scratch

The default `configs/tinystories.json` specifies the new model:

| Setting | Value |
| --- | ---: |
| Vocabulary | 4096 |
| Model dimension | 256 |
| Layers | 12 |
| Attention heads | 8 |
| Head dimension | 32 |
| MLP dimension | 1024 |
| Context length | 512 |
| Parameters, tied weights counted once | 10,654,976 |

RMSNorm and input/output weight tying are retained. This is a fresh model;
no earlier Sopranos or ablation checkpoint is loaded.

```sh
uv run --extra pretrain python -m training.pretrain
```

## Full training split

`pretraining.max_steps: null` means train for the configured number of complete
passes (`training.epochs: 1` by default). The official TinyStories training split
is streamed, encoded once, and cached at
`data/tinystories/vocab_4096/tinystories_train.bin`. The cache is memory-mapped for
training; RAM usage does not scale with the whole corpus. A manifest records its
source settings, tokenizer fingerprint, token count, and story count. A source
or tokenizer mismatch is rejected. The final short sequence and accumulation
group are included, so every token after the initial context token is a target.

The exact number of optimizer updates is computed from that token count,
context length, microbatch size, accumulation, and epochs. Warmup and cosine
decay therefore span the complete training run. The startup log reports the
story count, token count and planned optimizer updates.

“All TinyStories” takes precedence over a 200–500M-token estimate: the actual
count depends on the tokenizer and is not artificially capped to that range.
Validation stories are held out, never trained on. Validation BPB uses a fixed
1000-story prefix of the official validation split by default.

For a deliberately capped smoke run, `--max-steps 100` retains streaming training
without building the full token cache. It no longer represents a full pass.
`--prepare-only` fits/loads the tokenizer and, in full-dataset mode, prepares the
complete training cache without starting GPU training.

BPE is fitted on 10000 shuffled **training** stories by default, then used to
encode every training story. The fit sample size is configurable independently
of model training coverage. Existing tokenizers are reused. Use a new output
directory to intentionally train a different tokenizer. For reproducibility,
pin `pretraining.revision` to a Hugging Face commit; `main` follows updates.

## Training settings

- Microbatch: 16 sequences × 512 tokens.
- Accumulation: 4 microbatches, giving **32768 tokens per full optimizer update**.
- Peak LR: `3e-4`; AdamW betas `(0.9, 0.95)`; weight decay `0.1`.
- Warmup: first 2% of planned optimizer updates, rounded down.
- Cosine decay: peak LR to zero (`optimizer.cosine: 0.0` is the minimum LR).
- Global gradient-norm clipping: `1.0`, once before each optimizer update.
- Precision: `auto` enables BF16 autocast on supported CUDA GPUs and uses FP32
  elsewhere. Weights, gradient buffers and optimizer moments remain FP32.
- Evaluation remains FP32. Loss accumulation is weighted by actual target-token
  counts, including smaller final groups.

Require BF16 explicitly on a supported GPU:

```sh
uv run --extra pretrain python -m training.pretrain --device cuda --precision bf16
```

`--precision fp32` disables autocast. Checkpoint and evaluation intervals count
optimizer updates, not microbatches. Full-dataset preparation takes additional
CPU time and disk space before training; cache reuse avoids doing it again.
For Modal, place the checkpoint and tokenizer/cache directories on persistent
storage. No Modal job or paid GPU run is launched by these scripts.

## Checkpoints and inference

Under `checkpoints/tinystories/`:

- `last.pt`: latest periodic checkpoint, replaced by final weights at completion.
- `best.pt`: validation-selected checkpoint.
- `step_XXXXXXXX.pt`: periodic snapshots.
- `config.json`: portable architecture, tokenizer, precision, and derived schedule.
- `metrics.jsonl`: validation BPB, optimizer update count, LR, and tokens seen.

Checkpoints include weights, architecture, optimizer moments/schedule state,
seed, dataset revision setting, token counts, and tokenizer fingerprint. Writes
use temporary files and replacement. Existing `last.pt` files are not silently
overwritten by a new run. Exact mid-stream training resume is not implemented.

```sh
uv run python -m generation.inference --config checkpoints/tinystories/config.json "Once upon a time"
```

## Sopranos continued pretraining, later

`configs/cpt.json` matches the new architecture and reuses the exact TinyStories
tokenizer. It sets LR `5e-5`, at most 10 epochs, and validation-based early
stopping with patience 2. The trainer saves validation-selected `best.pt` and
last weights separately. If you change architecture or tokenizer location,
update both configurations consistently.

Only after TinyStories pretraining:

```sh
uv run python -m tokenizer.tokenizer --config configs/cpt.json --encode-only
uv run python -m training.cpt --config configs/cpt.json --init-from checkpoints/tinystories/last.pt
```

The encoding command creates Sopranos binaries using the saved tokenizer; it
does not fit a new one. Use `--force` only to intentionally replace existing
encoded splits. The CPT trainer checks the tokenizer fingerprint against the
pretraining checkpoint. Do not retrain or change token IDs between stages.

## Offline tests

Local JSONL files with `{"text": "story..."}` records can be configured via
`pretraining.train_file` and `pretraining.validation_file` for offline tests.

```sh
uv run python -m unittest discover -s tests
```

CUDA BF16 execution is tested only when a supported CUDA GPU is available.
