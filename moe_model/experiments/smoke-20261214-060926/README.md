# Five-update smoke results

Actual full-model A100 80GB run; five optimizer updates and 163,840 training tokens.
Fixed probes were collected at updates 0, 3 and 5. Each uses 128 held-out targets
per domain. All 128 layer/expert interventions were evaluated on all five domains.

- [Routing](routing.png) and [routing changes since initialization](routing_change.png).
- [Probe gradients](gradient_norm.png) and [relative gradient norms](relative_gradient_norm.png).
- [Expert output activations](output_rms.png), [gated activations](gated_output_rms.png), and [gate weights](selected_gate_mean.png).
- [Expert ablation effects](ablation.png) and [training/probe trajectories](trajectories.png).

The same few experts receive frequent selections across several domains. This
is early shared routing concentration, not evidence of mature domain expertise.
Removing individual expert contributions changes probe BPB by roughly -0.00150
to +0.00320 at this stage. Short probes and BF16 numerical effects limit how much
can be inferred from differences this small.

`measurements.jsonl` contains the raw statistics and selected token contexts;
`protocol.json` documents definitions. `run.json` links the W&B run and identifies
the persistent remote artifacts. Zero-valued conditional metrics for unused
experts must be read alongside selection counts.
