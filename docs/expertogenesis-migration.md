# Expertogenesis: standard-library migration plan

**Status: standard model primitives migrated; remaining pipeline is planned.**
Dense and MoE models now use `nn.RMSNorm(d, eps=1e-6)` and causal
`F.scaled_dot_product_attention`; remaining softmax uses standard PyTorch APIs.
The shared checkpoint loader maps legacy normalization `gamma` keys to `weight`.
The optimizer, tokenizer, data loaders, routing, positional embeddings, and
multi-domain training pipeline have not been replaced. The new 84M multi-domain
architecture/trainer is still not implemented. Existing TinyStories and
Sopranos checkpoint workflows remain usable through the shared loader.

Search for `STANDARD REPLACEMENT`, `NEW EXPERIMENT`, and `KEEP DEFAULT`/`KEEP CUSTOM`
in the source to find the annotated migration points.

## Target first experiment

The first model from the supplied proposal is the 16-expert model below. The
current `configs/tinystories_moe.json` is still the older small example and must
not be mistaken for this target.

| Setting | Target |
| --- | ---: |
| Transformer layers | 8 |
| Hidden dimension | 512 |
| Heads / head dimension | 8 / 64 |
| Context | 512 |
| Vocabulary | 16384, including reserved special tokens |
| Experts per layer | 16 |
| Selected experts per token per layer | 4 |
| Hidden dimension of each expert | 512 |
| Expert MLP | Two linear matrices, GELU |
| Positions | RoPE |
| Normalization | Pre-RMSNorm, then final RMSNorm |
| Weight tying | Input/output token weights tied |
| Shared experts | None |
| Dropout | 0.0 |

With the existing bias conventions, reference accounting gives approximately
**84,124,288 total parameters** and **33,694,336 active parameters per token**
after removing the learned absolute-position table for RoPE. These were computed
from a meta-device construction of the existing model with 16 experts, four
active, and aggregate MLP width 8192, then subtracting the positional table.
RoPE itself is not implemented by that calculation. They are estimates for the
planned architecture, not a claim that the current model already uses RoPE.

The active-parameter convention counts shared token/output weights, attention,
router and norms, plus four selected expert MLPs at every layer. Active compute,
resident parameter memory and optimizer-state memory are different quantities.
The selected expert identities can differ between tokens.

### Critical width mismatch

The present implementation sets:

```python
expert_dim = mlp_dim // num_experts
```

Thus the target needs `mlp_dim=8192` under the current API to produce 16 experts
with hidden dimension 512. Setting `mlp_dim=512` would produce 32-wide experts.
The future schema should use an explicit `expert_hidden_dim: 512` and derive
aggregate width, with compatibility support for the old schema.

## Replacement map

| Current custom component | Standard replacement | Important compatibility work |
| --- | --- | --- |
| `optim/adamw.py` | `torch.optim.AdamW` | Translate LR/betas, separate clipping and schedule, version checkpoint optimizer state |
| LR logic inside AdamW | PyTorch LR schedulers or HF cosine-with-warmup scheduler | Advance once per optimizer update; match warmup/endpoints/min LR explicitly |
| Legacy `model/dataloader.py` and duplicated MoE loader | `torch.utils.data.Dataset`/`IterableDataset` + `DataLoader` | Packing, token quotas, domain metadata and exact target coverage remain explicit project logic |
| Custom BPE train/encode/decode | HF Tokenizers byte-level BPE + HF fast-tokenizer interface | One saved vocabulary across all domains; adapters for trainer, generation, checkpoints and cache fingerprints |
| Custom RMSNorm | `torch.nn.RMSNorm` | Preserve explicit epsilon; `gamma` checkpoint keys become `weight`; compare numerics |
| Custom softmax | `torch.softmax` / `F.softmax` | Stable dtype policy, especially FP32 router probabilities |
| Manual attention score/mask/softmax/value product | `F.scaled_dot_product_attention` | Causal/padding mask behavior and eval dropout must be tested |
| Custom cross-entropy module | `F.cross_entropy` | Preserve next-token shifting, padding mask and token-weighted reduction |
| Learned position table | RoPE implementation with verified Q/K application | Architecture change, not an equivalent replacement for `nn.Embedding` |

Relevant standard APIs: [AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html),
[DataLoader](https://docs.pytorch.org/docs/2.15/data.html),
[RMSNorm](https://docs.pytorch.org/docs/2.15/generated/torch.nn.RMSNorm.html),
and [scaled dot-product attention](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html).

Keep `nn.Linear`, `nn.Embedding`, `nn.GELU`, `nn.Dropout`, `nn.Softmax`, `topk`,
`index_add_`, autocast and cross-entropy where already used: these are already
PyTorch primitives. The research-specific expert dispatch and diagnostics still
need an implementation; there is no single stock `nn.MoE` constructor that makes
this exact experiment automatically.

HF's [OLMoE implementation](https://huggingface.co/docs/transformers/model_doc/olmoe)
is a useful reference, but adopting an HF model class wholesale requires
checking its expert MLP structure, defaults, weight tying and parameter counts
against the requested two-matrix GELU architecture. Setting a model-class name
alone is not enough to guarantee the target experiment.

## Data plan: five known source domains

| Domain | Source | 100M pilot | 1B run |
| --- | --- | ---: | ---: |
| General knowledge | [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | 20M tokens | 200M tokens |
| Programming | [StarCoderData](https://huggingface.co/datasets/bigcode/starcoderdata) | 20M | 200M |
| Mathematics | [OpenWebMath](https://huggingface.co/datasets/open-web-math/open-web-math) | 20M | 200M |
| Creative writing | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | 20M | 200M |
| Educational text | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 20M | 200M |

For a later 2B-token run, allocate 400M tokens to each domain. Budgets are target
**training tokens**, measured with the same newly saved tokenizer. Equal document
sampling does not yield equal token budgets because document lengths differ.

Before implementing adapters:

1. Pin dataset revisions and record each selected configuration, language,
   partition, source text column and document identifier. Wikipedia requires an
   explicit language/snapshot selection; choose code-language scope deliberately.
2. Check schemas rather than assuming every source stores text in the same
   column. StarCoderData is gated: accept its access conditions in your own HF
   account and provide access through an appropriate secret when needed. Do not
   silently substitute another dataset if access is missing.
3. Create deterministic document-level training and held-out splits. Deduplicate
   across splits and check overlap across source domains. Do not split one
   document's token windows between training and validation.
4. Preserve code indentation and literal math/code syntax. The current dialogue
   cleaner collapses whitespace and unescapes HTML; it is not a safe universal
   multi-domain normalization policy.
5. Fit one byte-level BPE on balanced *training-only* samples from all five
   domains. Preserve arbitrary UTF-8 and whitespace; reserve EOS/PAD tokens
   within the 16384-token vocabulary. Save HF tokenizer artifacts and a hash.
6. Encode each source, retain document/domain IDs separately, then enforce quotas
   using encoded target-token counts. Source exhaustion should be reported,
   not silently replaced by repeated documents or a different mixture.
7. Pack within a domain and mix blocks for the first implementation. This keeps
   domain attribution simple. If mixing domains inside a block later, retain
   aligned per-token domain IDs for diagnostics. Never prepend domain labels to
   the text or pass domain IDs as model features.

[HF Datasets streaming](https://huggingface.co/docs/datasets/stream) can supply
bounded-memory source iterators. Dataset adapters, held-out splits, quotas and
packing remain experiment code even when standard DataLoader handles workers,
collation, pinning and iteration. Keep worker outputs on CPU; transfer tensors
to the accelerator in the training loop.

## Model changes beyond swapping primitives

### RoPE

Remove learned positional embeddings and their addition together. Apply rotary
position transforms to attention queries and keys before attention. Verify the
position-index convention, rotary dimension, frequency/base settings, causal
masking and inference positions. Do not invent an undocumented RoPE default.
This changes architecture; old dense checkpoints are not automatically the new
experiment's initialization.

### Initialization

Choose and record an explicit language-model initialization policy for embeddings,
attention projections, experts and router weights. The present modules inherit
PyTorch defaults; these need not match an HF model's initialization. Do not
silently change initialization while comparing expert granularities.

### Routing outputs and regularization

The current model returns only logits, and `nn.Sequential` forwards only hidden
states. The future forward path should expose:

- LM logits.
- Router logits/probabilities and selected expert IDs per layer, optionally
  aggregated to avoid retaining all routing tensors for logging.
- Differentiable load-balancing and router z-loss values.

Planned objective:

```text
loss = LM_loss + 0.01 * load_balance_loss + 0.001 * router_z_loss
```

Keep router softmax, logsumexp and auxiliary reductions in FP32 under BF16.
For one documented balancing convention, let `f[e]` be the fraction of selected
slots assigned to expert e (count / valid_tokens / top_k), and `p[e]` the mean
full-softmax probability. Then `E * sum(f[e] * p[e])` has uniform baseline 1.
Specify whether losses are averaged or summed over layers; coefficients are
not comparable across different normalizations.

Router z-loss can be the mean squared `logsumexp(router_logits)` over valid
tokens. Exclude padding from both auxiliary losses and routing diagnostics.
Specify and test whether selected gate weights are renormalized. The current
implementation retains the original selected softmax probabilities; preserve
that behavior unless making an explicit architecture/ablation decision.

### Specialization measurements

Log per-layer expert selection rates overall and by held-out domain. The
per-token selection-rate baseline is top_k / E = **25%** for this model; these
rates sum to four across experts. This differs from the slot-normalized f[e]
used in the balancing formula, whose uniform value is 1/16.

Use fixed held-out documents at every checkpoint. Save routing summaries,
expert entropy/utilization, balancing/z-loss, and token counts. Functional
ablation results should be evaluated separately from selection frequency.
Domain labels indicate source, not proof of semantic specialization; sources
can overlap and stylistic cues can affect routing.

## Ordered implementation passes

1. **Standard primitives (partly complete):** RMSNorm, softmax and causal SDPA
   are now migrated in both model implementations. CPU forward/gradient parity,
   causal behavior, train/eval dropout and legacy checkpoint loading are tested.
   CUDA BF16 tests remain hardware-gated. The custom CPT cross-entropy remains
   unchanged, and padding-aware attention belongs to the future data-pipeline work.
2. **Shared tokenizer and corpus preparation:** add five source adapters,
   deterministic held-out splits, common HF BPE, token-balanced caches and
   domain metadata. Verify exact token quotas and whitespace round trips.
3. **Target MoE architecture:** explicit expert hidden width, RoPE, router
   outputs, auxiliary losses, parameter accounting and routing diagnostics.
4. **New trainer:** a separate future `training/multidomain.py` using
   torch.optim.AdamW, standard DataLoader, external warmup/cosine scheduler,
   existing accumulation/BF16 principles, global clipping, W&B and checkpoints.
   It should not reuse the TinyStories-only script by merely changing a source.
5. **Reproducibility:** checkpoint model, optimizer, scheduler, scaler if any,
   RNG states, source/corpus/tokenizer hashes, domain sampling position and exact
   token count. Validate resume rather than assuming saved weights imply resume.
6. **Run gates:** offline multi-domain fixtures, then a short GPU smoke test,
   then the 100M pilot, then the 1B run only after routing/stability review.

Training defaults for that future trainer: global batch 32768 tokens,
LR 3e-4 -> 3e-5, 2% warmup, betas (0.9, 0.95), weight decay 0.1,
global norm clipping 1.0, BF16 on supported CUDA hardware, and one A100/H100
selected after a memory/throughput smoke test. Scheduler steps count optimizer
updates. The 1B budget needs about 30518 updates, with a partial final update;
the 100M pilot needs about 3052. Token-weight partial updates and all loss terms
consistently. New optimizer states and tokenizer artifacts need a versioned
checkpoint format; legacy custom AdamW/BPE files must remain loadable only by
their matching legacy path.

## Acceptance checks before training

- Exact total/shared/active parameter counts and 16/4 routing in all eight layers.
- Independent experts; finite, nonzero router/expert gradients.
- Dense attention versus SDPA parity at zero dropout and causal no-future leakage.
- RMSNorm parity with explicit epsilon and an explicit checkpoint-key migration.
- Byte/whitespace round trips for code, math, Unicode, tabs and newlines.
- No validation documents used for vocabulary fitting or training.
- Equal target-token budgets, correct final partial batch and preserved domain IDs.
- Auxiliary-loss normalization, masking, BF16 stability, and no domain-label inputs.
- Large-batch versus accumulated-gradient equivalence with the full objective.
- Optimizer/scheduler checkpoint reload and interrupted-run resume equivalence.
- No GPU job starts merely by importing code or editing configuration.
