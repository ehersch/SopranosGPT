# Next experiments: five-domain expert routing

## Starting point

The [bounded run report](../results/routing-50m-20261216-044547/README.md)
contains the current measurements and figures. The 84,386,432-parameter model has
8 shared layers, 3 loops (24 effective layers), and 16 experts with top-4 routing.
It stopped at the cooperative time limit after 39,877,120 tokens and 1,217 updates,
not the requested 50M tokens. Best/final validation BPB was 1.77494. Both `best.pt`
and `last.pt` are preserved on Modal Volume `sopranosgpt-training`, under
`expertogenesis/routing-50m-20261216-044547/pilot/`.

Fixed probes cover 8 reserved documents per domain, with 128 supervised tokens
per document. Whole-cache validation covers 16,384 tokens per domain. These are
different evaluations; their BPB values should not be substituted for each other.
The five domains are Wikipedia, Python code, OpenWebMath, TinyStories and
FineWeb-Edu. Source categories overlap and are not independent skill labels.

Observed leads, all from the final fixed document probes:

| Physical layer / loop | Expert | Source | Selection frequency | Mean on the other four sources |
| --- | ---: | --- | ---: | ---: |
| Layer 7 / loop 3 | 7 | Python | 88.67% | 17.50% |
| Layer 7 / loop 3 | 13 | Stories | 82.42% | 10.35% |
| Layer 7 / loop 3 | 6 | Mathematics | 66.80% | 18.14% |

Layer and expert IDs are zero based. These are candidate routing preferences,
not established functional specializations. Aggregate domain routing differences
were already present at initialization and did not increase monotonically with
training. Across validation tokens, mean previous-loop selection overlap was
67.56% and 81.24% for loops 2 and 3. The independent uniform top-4-of-16 baseline
is 25%; high overlap does not by itself imply collapse or useful computation.
No ablations were collected because the run stopped before completion.

## Priority 1: analyze the existing data without cloud training

Rebuild the current figures locally:

```sh
uv run --extra study python -m moe_model.experiments.plot results/routing-50m-20261216-044547/experiments
uv run --extra study python results/routing-50m-20261216-044547/plot_run.py
```

Add initialization-adjusted routing comparisons at steps 0, 250, 500, 750, 1000
and 1217. Normalize selection frequencies by top-k before treating them as
probability distributions. Compare domain pairs with total variation or
Jensen–Shannon divergence, and measure expert utilization/entropy separately.
Report whether individual domain preferences strengthened even if global domain
separation fell. Use physical layer and loop labels instead of implying 24
independent parameter sets.

Deliverables: routing trajectories, initialization-to-final changes, and a short
table of the strongest reproducible candidate preferences. This requires no new
GPU job. Document-level uncertainty cannot be recovered from the current aggregate
probe arrays alone; that requires evaluation with per-document outputs below.

## Priority 2: evaluate expert removals on the saved checkpoint

Implement an **evaluation-only entrypoint** that restores the exact saved model,
tokenizer, source/cache identity and fixed probe hashes. Do not start the trainer
or perform optimizer updates. This entrypoint does not exist yet; the existing
collector has ablation logic that can be reused.

Start with experts 7, 13 and 6 in physical layer 7, plus a small, predeclared set
of control experts from the same layer. Evaluate every intervention on every
domain, including both the original probes and a disjoint sample of reserved
documents that were not used to select candidates. Keep document IDs in the output.

Measure change in token-weighted content loss and BPB against the exact same
unmodified checkpoint. Bootstrap paired differences over documents, not adjacent
tokens. Repeat measurements in FP32 when effects are small enough that BF16 noise
could change the conclusion. Save the raw per-document baseline/intervention
losses and token/byte counts, not just the aggregate heatmap.

First remove a shared expert from **all loops**, matching existing collector
semantics. Then add a loop-specific intervention to ask whether the same expert
matters differently on each pass. Existing `ablated_expert` removes it on every
pass; it does not support loop-specific ablations yet. Preserve selected gate
weights without renormalizing or reassigning the removed contribution.

Evidence to seek: the code-preferring expert harms code more than other sources,
and more than matched controls do. Frequency alone is insufficient. If an expert
hurts every source similarly, report shared usefulness instead of domain expertise.
Do not select interventions on the same evaluation documents used for confirmation.

Deliverables: domain-by-intervention delta-loss/BPB heatmaps, document uncertainty,
and loop-specific effects. Begin with targeted interventions; measure their runtime
before expanding to the full 8-layer × 16-expert sweep. Request a fresh bounded
compute budget before launching; the remaining workspace balance is unknown.

## Priority 3: finish the 50M-token budget only if funds permit

About 10.12M training tokens remain. Extending training is secondary to testing
whether the current routing preferences matter. Do not restart from scratch or
change the learning-rate schedule halfway through the existing experiment.

Add explicit resume support to the bounded launcher before doing this: the current
`budget_train` entrypoint starts fresh and rejects existing checkpoints. Preserve
the exact saved configuration, optimizer, RNG, cursor and tokenizer. The generic
`train --resume` path is not the bounded 90-minute wrapper; do not use it as a
budget-safe substitute. Checkpoint before final diagnostic sweeps, since those
sweeps can themselves consume the remaining runtime allowance.

Deliverables: completed 50M-token checkpoint and a before/after comparison using
the same reserved documents. Stop if the agreed time or spending allowance is
reached; never automatically continue a budget run.

## Priority 4: a controlled comparison of looping

Train a fresh single-loop model and a fresh three-loop model with matched initial
weights, tokenizer, source revisions, data order and training-token budget. Keep
16 experts/top-4 and the same 8 physical layers. Measure wall time and, where
possible, compute rather than assuming looping costs exactly three times as much.

Report two comparisons separately:

- Equal training tokens: tests the effect of additional recurrent computation.
- Equal compute or wall-time allowance: tests whether looping is a better use of
  the available budget. This will generally give the models different token counts.

Use the same reserved evaluation documents and ablations. Changing the loop count
only at inference on the current checkpoint is a useful sensitivity test, but it
is not a trained unlooped baseline. Once a promising result appears, repeat with
at least three seeds before making a robust architecture claim.

Deliverables: per-domain validation learning curves, routing/ablation comparisons,
and explicit token/time budgets for each model. This needs separate funding;
do not launch it automatically from the analysis workflow.

## Priority 5: scale data after the measurements are convincing

Keep the 84M model and five sources for a 1B-token experiment. Target 200M tokens
per source only after preprocessing verifies that each source can supply its quota.
Use the broader document evaluation and checkpointed continuation implemented for
that run, and obtain a cost estimate from measured throughput before launching.
The previous budget estimate was roughly $60–$80, not a price guarantee or spending
cap; verify current rates and workspace credits at launch time.

A 5B-token follow-up should use an explicitly justified mixture. Measure available
unique TinyStories tokens before choosing equal 1B-per-source quotas. Distinguish
unique data from repeated exposure, and record the actual mixture in the manifest.

Keep model scaling separate: only after a usable 84M baseline, consider a
150–300M model or a larger expert pool as its own experiment. Change one major
factor at a time so differences remain interpretable. Do not combine a larger
model, more loops, a new mixture and a larger token budget into one comparison.

## Run and reporting rules

Every new cloud experiment needs an explicit budget decision. No jobs are launched
by this plan. Record the config/code revision, seed, source revisions, tokenizer
hash, actual target-token count, stop reason, elapsed time, charged usage when
available, and checkpoint locations. Runtime limits are not account billing caps.

Keep raw measurements alongside figures. Label missing ablations as missing, never
as measured zero. Report small or negative results, and reserve an untouched test
set for final claims rather than repeatedly tuning on the same document probes.
