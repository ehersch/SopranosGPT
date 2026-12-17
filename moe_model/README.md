# Mixture-of-experts transformer

This package implements a separate sparse MoE decoder with causal SDPA attention,
learned positions, pre-RMSNorm, GELU experts and tied input/output embeddings.
Each token routes to its top `active_experts` out of `num_experts`; selected
weights retain their full-softmax probabilities when combining expert outputs
(the selected weights are not renormalized). A single expert
uses an ordinary dense MLP.

`mlp_dim` is the **sum of all expert hidden widths**, so each expert has width
`mlp_dim / num_experts`. It must divide evenly. For example, 16 experts of width
512 require `mlp_dim=8192`. Dense model parameter counts do not describe this model.

| File | Purpose |
| --- | --- |
| `model.py` | Model and optional routing diagnostics (`MoEOutput`) |
| `layer.py` | Top-k routing, expert dispatch and auxiliary routing losses |
| `data.py` | Five-domain dataset preparation |
| `train.py` | Multi-domain training and evaluation |
| `experiments/` | Experiment collection, plots and preserved smoke results |

[Four-expert example and configuration](../docs/moe.md) uses
`configs/tinystories_moe.json`. The separate [five-domain training guide](../docs/expertogenesis-training.md)
covers `configs/expertogenesis.json`, the approximately 84.4M-parameter model,
16 experts with top-4 routing, data preparation and Modal launch.

```sh
./scripts/run_moe_pilot.sh
```

Read the training guide for required data and cloud setup before launching.
[Experiment records](experiments/README.md) distinguish smoke measurements from
full training results. [Migration notes](../docs/expertogenesis-migration.md)
record design decisions and remaining replacement work.

## Looped depth

The [looped five-domain configuration](../configs/expertogenesis_looped.json) sets
`num_loops=3`: eight shared blocks produce 24 effective layers. It retains 16
experts/top-4 and the baseline parameter count. Both ordinary forward and routing
forward execute every loop; auxiliary losses average across effective depth.
See the [looped training guide](../docs/expertogenesis-training.md#looped-five-domain-experiment)
for launch commands, routing overlap metrics and checkpoint semantics.


## Research project location

Future looped routing architecture experiments live in the standalone private
[LoopedMoE repository](https://github.com/ehersch/LoopedMoE) (`../LoopedMoE`).
This package remains as the historical SopranosGPT-compatible implementation.
See [extraction details](../docs/looped-moe-extraction.md).
