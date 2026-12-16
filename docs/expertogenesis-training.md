# Five-domain MoE pilot

Launch detached in the flappy workspace with `./scripts/run_moe_pilot.sh`.
The orchestrator prepares all five sources on CPU, runs three optimizer updates
with the full architecture on one A100 80GB, then starts a fresh pilot. Failure
in preparation or smoke training prevents the pilot from starting.

## Architecture and budget

`configs/expertogenesis.json` specifies 8 layers, dimension 512, 8 heads,
learned positional embeddings, context 512, native RMSNorm and causal SDPA, tied 16,384-token embeddings,
and 16 independent two-matrix GELU experts per layer (hidden dimension 512),
with top-4 routing. Router probabilities are computed in FP32 and selected
probabilities are not renormalized. There is no shared expert or token dropping.
The implementation has 84,386,432 unique parameters, approximately 33,956,480
active per token (including the tied embedding table in the shared count).

The pilot consumes exactly 10M target tokens: 2M each from English Wikipedia,
StarCoderData Python, OpenWebMath, TinyStories, and FineWeb-Edu sample-10BT.
This is a sampled pilot, not a complete pass through all five enormous datasets.
The proposed later budget is 1B tokens; it is not launched automatically.
Source revisions are resolved before preprocessing and saved with the cache.

The tokenizer is HF Tokenizers byte-level BPE, fitted on up to 2MB of training
text per domain. Validation documents are reserved before tokenizer fitting;
reserved text hashes are excluded globally from training. Exact document
hashes are deduplicated across sources. Near-duplicate and substring detection
are not implemented. Domain labels serve metrics only, never model inputs.
Validation is 16,384 target tokens per domain. Cache construction fails rather
than repeating a domain if its requested quota cannot be filled.

## Training and artifacts

PyTorch AdamW, FP32 parameters and optimizer states, BF16 CUDA autocast,
8 sequences per microbatch, 8 accumulation steps, and context 512 give 32,768
nominal tokens/update. Tail blocks/groups use their actual valid-token counts.
The pilot takes approximately 306 optimizer updates, with an exact count
computed from packed blocks. Peak LR 3e-4, minimum 3e-5, 2% update warmup,
cosine decay, betas (0.9, 0.95), weight decay 0.1, global gradient norm clipping
1.0, balance loss coefficient 0.01, and router z-loss coefficient 0.001.

Checkpoints are atomic and committed to Modal Volume `sopranosgpt-training`
at `/artifacts/expertogenesis/<run-id>/{smoke,pilot}` every 250 updates and at
the end. Each contains model, optimizer, config, cache identity, data cursor,
RNG state, and token count. `best.pt` tracks overall validation BPB.
The standalone trainer accepts `--resume /path/to/last.pt`; use the exact saved
configuration and cache. The launcher rejects an existing output checkpoint
rather than silently overwriting or resuming it. On interruption, work since
the last committed checkpoint can be lost.

W&B project `expertogenesis` logs LM loss, auxiliary losses, LR, gradient norm,
throughput, token counts, and overall/per-domain validation BPB. `routing.json`
records per-domain, per-layer expert-selection probabilities (uniform baseline
4/16 = 0.25). `wandb_run.json` records the dashboard URL. Credentials come only
from Modal Secrets `sopranosgpt-wandb` and `sopranosgpt-huggingface`.

Local verification: `uv run --extra moe python -m unittest discover -s tests`.
The small fixture test exercises cache preparation, token accounting, training,
and checkpoint loading without downloading public corpora.

The trainer is `moe_model/train.py`, data preparation is `moe_model/data.py`,
and the model is the existing `moe_model/model.py` (`SopranosGPT`).
Run locally only when ready: `python -m moe_model.train --prepare-only`, then
`python -m moe_model.train`. The default config is `configs/expertogenesis.json`.
`mlp_dim=8192` is the aggregate width: 16 experts each with width 512.
No separate transformer implementation is used.

## Looped five-domain experiment

`configs/expertogenesis_looped.json` keeps the same five sources, balanced 10M-token
pilot, optimizer and 16-expert/top-4 architecture, with `num_loops=3`.
Eight physical layers run in order three times: **24 effective layers**, with
84,386,432 unique parameters. Attention, routers, experts and norms are shared
across loops. Token/position embeddings are applied once; the final norm and head
are applied after the last loop. Hidden states remain connected through all loops
for backpropagation. There is no adaptive halting or loop-specific embedding.

This adds roughly three times the block computation, not three times the stored
parameters. `active_per_token` still describes parameters active in one traversal;
it does not count repeated parameter applications or the union of experts chosen
across loops. Auxiliary balance and z losses are averaged over all effective
layers so their coefficients do not grow with loop count. Omitting `num_loops`
retains the original single-pass behavior and state-dictionary keys.

Prepare and train locally:

```sh
uv run --extra moe python -m moe_model.train --config configs/expertogenesis_looped.json --prepare-only
uv run --extra moe python -m moe_model.train --config configs/expertogenesis_looped.json
```

For a detached full-architecture five-update GPU smoke test only:

```sh
uv run --extra cloud --extra moe modal run --profile flappy --detach cloud/moe_pretrain.py::smoke_test --looped
```

For preparation, three-update smoke and then the fresh 10M-token pilot:

```sh
./scripts/run_moe_pilot.sh --looped
```

These commands launch cloud work when executed. The unlooped configuration and
launcher defaults remain available as the baseline. Compare validation per domain,
throughput and both equal-token and equal-compute budgets before expanding experts.
The small CPU fixture verifies implementation, not full-size GPU memory or speed.

`routing.json` stores selection probabilities over effective depth in loop-major
order (`loop * 8 + physical_layer`), plus `num_loops` and `layers_per_loop`.
`previous_loop_expert_overlap[domain][loop-1][layer]` is the mean fraction of
selected experts also selected for that token in the preceding loop at the same
physical layer. Its random independent uniform baseline is 4/16 = 0.25.
High overlap alone does not establish collapse; compare selection balance and
validation behavior too. Probe activations likewise use effective depth, while
gradient statistics describe shared physical parameters accumulated across loops.
Ablations remove a physical expert from every loop. Saved configs retain the loop
count, and resume rejects a different configuration.

### One-billion-token run

Keep the looped model and all five datasets, with 200M training tokens per source:

```sh
./scripts/run_moe_pilot.sh --looped --token-budget 1000000000
```

The explicit budget is propagated through preparation, smoke and training. It
uses a separate budget-specific data cache and a fresh timestamped run directory.
This starts fresh weights rather than extending the completed 10M-token pilot.
The existing short expert probes remain enabled; multi-document probes are not
implemented yet. The GPU function has a 24-hour timeout; checkpoints persist, but
the launcher does not automatically resume across that timeout.

## Main routing study: 1B tokens

Use the dedicated study configuration and launcher flag:

```sh
./scripts/run_moe_pilot.sh --routing-study
```

This selects `configs/expertogenesis_routing_1b.json`: the same 84.4M model,
8 shared layers repeated 3 times, 16 experts/top-4, and 1B fresh training tokens
(200M per source). It uses a separate `routing-data-v2` cache, reserves up to
1,024 documents per source, and evaluates 65,536 target tokens per domain.
Preparation fails if a source cannot supply its quota; there are no automatic repeats.

Routing probes use seeded samples of **8 distinct reserved documents per domain**,
128 input/target tokens per document. Documents shorter than 129 tokens are skipped;
these are fixed-prefix probes, not a representative estimate of all document lengths.
`experiments/protocol.json` records document hashes and sampling definitions.
The reserved documents are excluded globally from training. Probe loss, gradients,
activations and ablations aggregate all 1,024 supervised tokens per domain.
The tokenizer is fitted only on training text.

Probes and validation run every 1,000 updates, with ablations every 10,000 updates
and at completion. Routing includes effective depth and loop overlap. Gradients
refer to shared physical parameters. The final ablation figure aggregates by
physical layer, expert and domain; intermediate measurements remain in JSONL.

After preparation and the three-update smoke test, the launcher queues training
without waiting for its completion. Training checkpoints and queues a continuation
after approximately six hours of optimizer updates, allowing the study to span
multiple GPU invocations. Each continuation restores the optimizer, model, cursor,
RNG and original W&B run. `pilot/progress.json` reports `complete: true` only when
all training tokens have been consumed. A completed setup/orchestrator call does
not mean the queued training has finished.

This is cooperative continuation, not recovery from every possible crash: an
exception or preparation timeout still needs inspection. To explicitly continue
from an existing committed checkpoint, use its run ID:

```sh
uv run --extra cloud --extra moe modal run --profile flappy --detach \
  cloud/moe_pretrain.py::train --run-id YOUR_RUN_ID --routing-study --resume
```

Use the same code/config/cache when resuming. Download the run's
`expertogenesis/YOUR_RUN_ID/pilot/experiments` directory from Volume
`sopranosgpt-training` and render with:

```sh
uv run --extra study python -m moe_model.experiments.plot PATH_TO_DOWNLOADED_EXPERIMENTS
```

The older `--looped --token-budget 1000000000` command retains the pilot probe
settings. Prefer `--routing-study` for the main experiment.

## Bounded 50M-token routing study

For a small workspace balance, use this entrypoint instead of the 1B launcher:

```sh
uv run --extra cloud --extra moe modal run --profile flappy --detach \
  cloud/moe_pretrain.py::budget_study
```

`configs/expertogenesis_routing_50m.json` keeps the 84M looped model and eight
held-out document probes per domain. It trains on 10M tokens from each of the five
sources, reusing the pilot tokenizer and reserved documents in `data-v1` with
its pinned source revisions. Validation uses 16,384 tokens per domain. The new
50M-token cache is built without changing the completed pilot cache.

Preparation has a 30-minute hard timeout. GPU execution has a 90-minute hard
timeout and requests a checkpointed stop after 75 minutes of training-process
runtime. There is **no automatic continuation** for this budget. The nominal
resource charges for the two timed functions are about $5.1 at the rates checked
when configuring this run, plus small orchestration overhead, before credits.
This is a runtime bound, not an account billing cap; other workspace activity and
platform retries are outside that estimate.

Weights/optimizer/cursor/RNG are checkpointed after update 1, every 100 updates,
and at a cooperative stop. Probes and validation run every 250 updates and at
stopping; ablations run at completion. Check `pilot/progress.json`: a time-limited
run may stop before all 50M tokens. A hard timeout can lose work after the latest
committed checkpoint. Manual continuation requires a separate budget decision.
