# Configuration

Edit `configs/default.json` to set model architecture, dropout, optimizer parameters,
training settings, generation defaults, device (`auto`, `cpu`, `cuda`, or `mps`),
and paths. Paths in JSON are relative to the configuration file.
`context_len` controls both the input window and positional embeddings; there
is no separate sequence-length setting to keep synchronized.

```sh
uv run python -m training.cpt
uv run python -m evaluation.evaluate
uv run python -m generation.inference "Tony:"
uv run python -m tokenizer.tokenizer
```

Each command accepts `--config path/to/other.json`. Inference flags such as
`--temperature`, `--max-new-tokens`, `--checkpoint`, and `--device` override
configuration defaults for that invocation.

In Python:

```python
from config import load_config, get_device, build_model

config = load_config()
device = get_device(config["device"])
model = build_model(config, device)
print(config["model"]["d"])
```

The default configuration matches the existing `checkpoints/legacy/model.pt`. After changing
architecture, train a new checkpoint and use that same configuration for
inference and evaluation, including the number of attention heads. Save a copy
of each experiment's JSON beside its checkpoint. Changing `vocab_size` also
requires rebuilding the tokenizer and token files before training; do not mix
checkpoints and tokenizers from different vocabularies.

`model-configs.json` was an invalid JSON sketch and has been replaced by
`configs/default.json`. Importing the training or evaluation modules no longer starts a run.

## Tokenizer vocabularies

Vocabulary size is now set once, in the `tokenizer` section:

```json
"tokenizer": {
  "vocab_size": 4096,
  "output_dir": "../data/tokenized/vocab_{vocab_size}"
}
```

The model's vocabulary size is derived automatically. `paths.data_dir` holds
source `train.txt`, `val.txt`, and `test.txt`. The tokenizer directory holds
`tokenizer.pkl` and the corresponding `train.bin`, `val.bin`, and `test.bin`.
The output template creates a separate directory for each vocabulary size.
Use a distinct output_dir for different corpora even if vocabulary sizes match.
The original 2048-vocabulary artifacts have been copied into the new directory;
the original files remain available.

After changing the size, run:

```sh
uv run python -m tokenizer.tokenizer
uv run python -m training.cpt
uv run python -m evaluation.evaluate
```

BPE is trained only on `train.txt`; that tokenizer encodes all three splits.
To encode new text with an existing tokenizer without fitting new merges:

```sh
uv run python -m tokenizer.tokenizer --encode-only --force
```

Existing outputs require `--force` to replace. Supported vocabulary sizes are
256 through 65536, using uint16 token files. If the corpus cannot supply enough
merges, preparation fails rather than silently saving a smaller vocabulary.
Use a new checkpoint path for each experiment; changing vocabulary requires a
new model training run. Keep the matching config with the checkpoint.
Accuracy and token perplexity across different tokenizers are not directly
comparable because the token prediction tasks differ.

## Model scope

This repository builds dense transformers. MoE and shared-block routing research
lives in [LoopedMoE](https://github.com/ehersch/LoopedMoE). Expert counts greater
than one are rejected with a migration message.
