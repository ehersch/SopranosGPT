# Vocabulary versus backbone study

Run all six configurations:

```sh
uv run --extra study python -m study.run
```

The experiment is controlled by `study/config.json`. It is separate from the
ordinary `configs/default.json`, so study runs do not replace `checkpoints/legacy/model.pt` or existing
training artifacts. Paths are relative to the study config. No data is fetched.
The sole optional dependency is matplotlib for plots; training uses the existing
PyTorch model and custom AdamW. The model now accepts explicit `mlp_dim`, with
its existing 4× dimension as the backward-compatible default.

The supplied budget is a **short, single-seed pilot**: 500 A1 batch steps,
approximately 1.913 trillion estimated training FLOPs per run. All runs stop at
or below this budget; the rounding difference is less than one batch step.
This is about half an A1 dataset pass, not a convergence experiment. Choose a
larger `reference_steps` and a new `output_dir` for a longer study. For example,
18820 reference steps approximate the old 20-epoch A1 training budget, but will
be substantially slower on CPU. Keep the optimizer unchanged across runs.
Use separate configs/output directories for additional seeds.

BPEs are trained independently on training text only; validation/test text is
never used to fit merges. Tokenizers and binaries live under
`results/tokenizers/{vocab_size}`. Weighted incremental BPE training avoids
rescanning the complete corpus for every merge; ties are resolved consistently
by lexicographic pair order. This can yield different merges from the old
first-observed tie-breaking tokenizer, so all study runs use freshly fitted BPEs.
Source splits are never shuffled or regenerated. `splits.json` hashes the exact
cleaned UTF-8 strings used for each split. Changes to the config or split text
require a new study output directory. Completed runs are reused; interrupted
runs restart from their seed (there is no mid-run resume).

```sh
uv run --extra study python -m study.run --prepare-only
uv run --extra study python -m study.run --runs A1 B3
uv run --extra study python -m study.report study/results
uv run python -m unittest study.test_study
```

Outputs include per-run `history.json`, `summary.json`, `best.pt`, `final.pt`,
`samples.json`, and `inference_config.json`. The report aggregates CSV tables and
PNG/SVG figures for BPB curves, final vocabulary comparison, compression,
parameter allocation, and throughput. Evaluation/checkpoint work is excluded
from reported training compute and throughput. Throughput tokens differ in
byte size; the report includes corpus-average estimated byte throughput too.

Use a checkpoint with the ordinary inference CLI:

```sh
uv run python -m generation.inference --config study/results/A1/inference_config.json "Tony:"
```

The study checkpoints contain architecture metadata in addition to weights.
The shared loader supports these and the old plain state dictionaries.
Study inference configs point to `final.pt`; replace that path with `best.pt`
to sample the validation-selected checkpoint instead.

BPB uses exact vocabulary byte lengths and scores every target token once.
Evaluation covers full validation/test splits with final partial windows,
while training BPB uses a fixed 32768-byte training prefix for affordable
learning curves. Blocks have a one-token predecessor and reset positional
indices; the first block is conditioned on a fixed newline byte token. This
ensures every tokenizer is evaluated on exactly the same text bytes. No EOS
special token is invented; existing text markers are ordinary text.

Estimated training FLOPs per step are:

```
6 * batch * [layers * (4*T*d² + 2*T*d*mlp_dim + 2*T²*d) + T*d*vocab]
```

The factor 6 combines two FLOPs per multiply-add and approximately three times
forward work for forward+backward. Full dense attention matrices are computed
by the existing implementation even though the causal half is masked. This
estimate excludes non-matmul operations and is not a wall-clock equality.
No inference/evaluation FLOPs count toward the training budget.

Parameter allocation reports token embeddings (tied, counted once), positional
embeddings, transformer backbone including final norm, and output bias. The
proposed B1/B2 models differ from A1 by +5.03%/-3.30%; B3 differs by +0.39%.
The study preserves the requested architectures rather than silently resizing
them to an exact count. A1 versus B3 is the closest fixed-parameter comparison.
A-series fixes the backbone but changes total parameter count. Different
vocabularies also change the amount of raw text in a 256-token context.

Interpret results as performance at the specified budget, not proof of a
universal optimum. Repeated seeds, larger budgets, and possibly more exact
parameter-matched controls are needed to establish a robust preference.
Never rank these tokenizers by token cross-entropy or perplexity.
