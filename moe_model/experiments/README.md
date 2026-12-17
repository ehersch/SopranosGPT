# Expert specialization diagnostics

Collectors are configured by the `experiments` section in
`configs/expertogenesis.json`. They use the existing `moe_model` implementation.

- Training gradient norms are measured after accumulation, before clipping,
  and include LM, balancing and router z-loss. Relative norms divide by the
  expert parameter norm.
- Fixed probes use the first 128 target tokens of the first held-out block in
  each domain. All domains use the same target-token count. Separate backward
  passes measure **LM-only** gradients without optimizer updates.
- Routing frequency is selections / valid tokens (uniform baseline 4/16=0.25).
  Gate means and output RMS are conditional on selection. Output RMS is recorded
  before and after gating, before residual addition/dropout. Unselected entries
  are zero with selection counts provided to distinguish missing observations.
- Examples record the strongest selected gate per expert on each fixed probe,
  with input-token context. These are illustrative, not a representative corpus sample.
- Final ablations zero one expert contribution in one layer, preserving that
  layer's routing assignments and gate weights. Later layers may reroute.
  Baselines use the same batched evaluation. Positive delta BPB means removal
  hurts. No gate renormalization or reassignment is applied.

Probe passes run in eval mode, preserve RNG state, and clear their gradients
before returning to training. Raw activation tensors are not retained. The
collector does not perform additional optimizer updates. The protocol and raw
measurements are saved alongside checkpoints under `experiments/`.

Render plots locally:

```sh
uv run --extra study python -m moe_model.experiments.plot PATH_TO_EXPERIMENT_RESULTS
```

The `smoke-*` directory contains actual five-update GPU measurements and PNG
plots. Five updates test instrumentation and early dynamics; they do not
establish mature specialization. Short contiguous probes can reflect document
style or token composition. A longer study should use multiple documents,
controlled cross-domain examples, multiple seeds, and matched token statistics.

Launching a Modal job requires explicit user approval. The smoke-only entrypoint
`cloud/moe_pretrain.py::smoke_test` stops after five optimizer updates and does
not transition to the pilot.

## Main 1B-token study

Run `./scripts/run_moe_pilot.sh --routing-study` for the 84M looped model, 200M
training tokens per source, and eight fixed held-out document probes per domain.
[Study configuration and continuation](../../docs/expertogenesis-training.md#main-routing-study-1b-tokens)
describe sampling, automatic six-hour checkpoint continuation, and artifact paths.
The study records routing and activations by effective depth; expert gradient and
ablation arrays use physical layers because their weights are shared across loops.

## Next experiments

The [prioritized experiment plan](../../docs/next-experiments.md) starts with local
analysis and targeted evaluation-only expert removals on the saved 39.88M-token
checkpoint, before further training or model scaling. It distinguishes implemented
commands from evaluation/resume support that still needs to be added.
