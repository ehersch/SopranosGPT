# Data preparation

Run commands from the repository root. Sopranos episode transcripts are collected
by `scraper.py` into `data/raw/`. `prepare.py` normalizes Unicode and whitespace,
removes zero-width characters, and joins episodes with `<|endoftext|>` boundaries.

```sh
uv run python -m data.prepare
```

Preparation sorts episode filenames, shuffles with seed 42, then assigns 80% to
training, 10% to validation and the remainder to test. Text inside each episode
stays in order. This regenerates `train.txt`, `val.txt`, and `test.txt`; preserve
the existing splits when comparing runs.

## Tokenization and continued pretraining

The legacy model uses its own 2,048-token vocabulary. TinyStories/CPT/SFT use the
same pretrained 4,096-token byte BPE mapping. Token counts depend on that mapping;
counts from different vocabularies are not interchangeable.

```sh
uv run python -m tokenizer.tokenizer --config configs/cpt.json --encode-only
```

The original pretrained tokenizer must already be at the configured output path.
Do not fit a replacement tokenizer for pretrained weights. See the
[TinyStories preparation guide](../docs/tinystories.md) for dataset downloads,
training-only tokenizer fitting and token caches.

## Dialogue SFT examples

```sh
uv run python -m data.build_sft
```

`build_sft.py` reconstructs episode assignments by exact matching against the
existing CPT splits, builds dialogue context/reply pairs, and writes JSONL splits,
a manifest and previews under `data/sopranos_sft/`. It preserves episode separation,
deduplicates exact pairs with held-out splits taking precedence, and records the
tokenizer hash. Only response and end-marker tokens receive supervised labels.
The trainer validates the manifest and does not read the test split.

See the [SFT workflow](../docs/sft.md) and [diagnostic report](../results/sft_diagnosis/README.md).
