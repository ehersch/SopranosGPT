# SopranosGPT

I built a small language model to see how much data and training it takes to pick
up language patterns from The Sopranos. It started with transcripts, then grew
into a 10.65M-parameter model pretrained on TinyStories and adapted to dialogue.

Read the [project narrative](narrative/README.md) for the experiments, generated
text, and what didn't work.

![Learning curves](results/learning_curves.png)

## What I built

A decoder-only transformer in PyTorch with a custom byte BPE tokenizer and AdamW
optimizer. The main model has 12 layers, hidden width 256, eight attention heads,
a 4,096-token vocabulary, and a 512-token context. It uses RMSNorm, GELU,
learned positional embeddings, and tied input/output embeddings.

The original transcript-only model has 449K parameters. A
[vocabulary experiment](study/results/report.md) compares smaller tokenizers
under roughly matched compute budgets.

## What happened

- **TinyStories:** 836M training tokens produced readable story continuations,
  with consistency errors and weak question answering.
- **Sopranos continued pretraining:** validation bits per byte fell from 1.9911
  at epoch 1 to 1.8491 at epoch 6. The text became more like dialogue.
- **Dialogue fine-tuning:** the model learned when to end a reply much more
  clearly than it learned to answer well. Separating reply content from end
  markers made that visible.

[Training results](results/README.md) · [Dialogue diagnostics](results/sft_diagnosis/README.md)

## Running it

Use Python 3.12+ and [uv](https://docs.astral.sh/uv/). Run commands from this directory.

```sh
uv sync --extra pretrain --extra study

# Prepare TinyStories and train locally
uv run --extra pretrain python -m training.pretrain --prepare-only
uv run --extra pretrain python -m training.pretrain --device cuda --precision bf16

# Generate with your matching config, checkpoint, and tokenizer
uv run python -m generation.inference --config path/to/config.json "Once upon a time"

# Run offline tests
uv run python -m unittest discover -s tests
uv run python -m unittest study.test_study

# Rebuild the overview plot from saved metrics
uv run --extra study python results/plot_learning_curves.py
```

Transcripts, corpus splits, token caches, tokenizer artifacts, and model weights
are kept locally and are not distributed here. Generation requires the matching
checkpoint and tokenizer; this isn't a download-and-chat package.

More detail: [data preparation](data/README.md),
[TinyStories and continued pretraining](docs/tinystories.md),
[SFT](docs/sft.md), [inference](docs/inference.md), and
[Modal training](docs/modal-pretrain.md). The Modal guide describes my original
workspace; use your own profile, secret, and Volume.

## Limits

This was a learning project. The adapted model hasn't had a final untouched-test
evaluation, and the saved generations aren't a controlled comparison across all
stages. Lower validation loss doesn't establish good conversation. Weights and
optimizer state are saved locally, but exact interrupted-training resume isn't
exposed by these trainers.

## License

[MIT](LICENSE) for original code. Third-party transcripts, datasets, papers,
and model/tokenizer artifacts aren't covered by that license. This project is
not affiliated with The Sopranos or its rights holders.
