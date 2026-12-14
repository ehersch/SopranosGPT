# Generate text

From the project directory, run:

```sh
uv run python -m generation.inference "Tony: What happened to the" --max-new-tokens 100
```

Or enter your prompt at the terminal's `Prompt:` line:

```sh
uv run python -m generation.inference --max-new-tokens 100
```

The output includes your prompt followed by the generated continuation.
The default legacy configuration uses `checkpoints/legacy/model.pt` and
`data/tokenized/vocab_2048/tokenizer.pkl`, and selects
CUDA, Apple MPS, or CPU automatically. You can specify `--device cpu`.

Use `--temperature 0` for greedy generation, or adjust the default temperature
of `0.8` and `--top-k 50` for sampling. `--top-k 0` samples from all tokens.
`--seed 42` makes sampling reproducible on the same device and environment.
Generation uses the most recent context window when the prompt or continuation
exceeds the model's context length. There is no end-of-sequence token, so
generation runs for `--max-new-tokens` tokens.

For another checkpoint, pass `--checkpoint path/to/model.pt` and its matching
`--tokenizer path/to/tokenizer.pkl`. Pass `--config path/to/config.json` with the architecture used for that checkpoint.
Only load tokenizer pickle files you trust.
