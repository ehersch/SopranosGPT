# SopranosGPT

A decoder-only causal transformer built in PyTorch. The current model is
pretrained from scratch on TinyStories, then adapted to Sopranos dialogue by
continued pretraining and response-only supervised fine-tuning (SFT). Local
training logs, checkpoints and evaluation reports cover all three stages.

![Learning curves for all three training stages](results/learning_curves.png)

[Results and metric definitions](results/README.md) · [SFT workflow](docs/sft.md)

Rebuild this figure offline with
`uv run --extra study python results/plot_learning_curves.py`.

## Current model architecture

The active large-model configuration is [configs/tinystories.json](configs/tinystories.json).

| Component | Configuration |
| --- | --- |
| Parameters | **10,654,976** (tied weights counted once) |
| Tokenizer | Custom UTF-8 byte BPE, **4096 tokens** |
| Transformer blocks | **12** |
| Hidden dimension | **256** |
| Attention | PyTorch causal SDPA, **8 heads × 32 dimensions** |
| Feed-forward network | **256 → 1024 → 256**, GELU activation |
| Normalization | PyTorch RMSNorm (`eps=1e-6`) before each sublayer and at the output |
| Positions | Learned absolute embeddings for **512 positions** |
| Context length | **512 tokens** |
| Dropout | **0.1**, including embeddings, attention and residual branches |
| Output | Linear projection to 4096 logits, tied to input token embeddings; separate bias |

Each block computes:

```text
x = x + dropout(causal_attention(RMSNorm(x)))
x = x + dropout(Linear_1024_to_256(GELU(Linear_256_to_1024(RMSNorm(x)))))
```

The full network is:

```mermaid
flowchart TD
    A[Input token IDs] --> B[Token embeddings + learned positional embeddings]
    B --> C[Embedding dropout]
    C --> D[12 pre-RMSNorm transformer blocks]
    D --> E[Final RMSNorm]
    E --> F[Tied vocabulary projection + bias]
    F --> G[Next-token logits: 4096 classes]
```

Parameter allocation:

| Part | Parameters |
| --- | ---: |
| Tied token embeddings / vocabulary projection | 1,048,576 |
| Positional embeddings | 131,072 |
| 12 transformer blocks | 9,470,976 |
| Final RMSNorm | 256 |
| Output bias | 4,096 |
| **Total** | **10,654,976** |

Implementation: [model/model.py](model/model.py), [model/layer.py](model/layer.py),
[model/attention.py](model/attention.py), and [model/embeddings.py](model/embeddings.py).
Checkpoint parameter names and model computations are unchanged by the repository reorganization.

## Training

TinyStories pretraining uses **one complete pass through the training split**.
CPU preparation fits the BPE on a configurable 10000-story training sample,
encodes every training story, and caches the token IDs. The exact cache size
sets the optimizer-update count; the model is not capped at 200–500M tokens.
Validation text is held out. [Full data/training details](docs/tinystories.md).

| Setting | Value |
| --- | --- |
| Effective batch | **32768 tokens** = 16 sequences × 512 tokens × 4 microbatches |
| Optimizer | Custom AdamW, betas (0.9, 0.95), epsilon 1e-8, weight decay 0.1 |
| Learning rate | Peak 3e-4, linear warmup for 2% of optimizer updates, cosine decay to zero |
| Gradient clipping | Global L2 norm 1.0, once per optimizer update |
| Precision | BF16 autocast on supported CUDA GPUs; FP32 weights, gradients and moments |
| Evaluation | Held-out validation BPB; default 1000-story validation sample |
| Checkpoints | Latest, validation-selected best, and periodic step snapshots |

The plain Sopranos-only legacy model has **448704 parameters**, 6 layers,
dimension 64 and vocabulary 2048. Its configuration is
[configs/default.json](configs/default.json); its checkpoint is preserved at
`checkpoints/legacy/model.pt`. It is separate from the large TinyStories run.

## Repository layout

```text
configs/       Model, training, tokenizer and cloud settings
model/         Dense embeddings, attention, RMSNorm and transformer blocks
moe_model/     Sparse MoE model and per-token expert routing
optim/         Custom AdamW, scheduling and global norm clipping
loss/          Original cross-entropy implementation
training/      TinyStories pretraining, Sopranos CPT, response-only SFT and W&B tracking
cloud/         Modal full-training and smoke-test launchers
scripts/       Detached full-pretraining launch command
generation/   Autoregressive inference
evaluation/   Local checkpoint evaluation
tokenizer/    BPE training, encoding and decoding
data/         Existing source splits, preprocessing scripts and token artifacts
study/        Vocabulary/backbone ablation runner and preserved results
tests/        Unit and offline integration checks
docs/         Workflow documentation and historical training notes
checkpoints/  Local model checkpoints
artifacts/    Local smoke-test results and logs
references/   Scaling-law papers
plots/        Existing training figures
```

## Commands

Run commands from the repository root. Training entrypoints are Python modules.

**Detached full pretraining on Modal, workspace/profile `flappy`:**

```sh
./scripts/run_full_pretrain.sh
```

This uses one L4, CPU preparation first, a persistent Modal Volume, and remote
W&B logging. Create Modal Secret `sopranosgpt-wandb` with `WANDB_API_KEY` before
launching. [Setup, checkpoint locations and detachment](docs/modal-pretrain.md).
Existing running Modal jobs continue using their uploaded code snapshot.

**Short GPU integration smoke test:**

```sh
uv run --extra pretrain --extra cloud modal run --profile flappy cloud/smoke.py
```

[Smoke-test details](docs/modal-smoke.md). Its W&B metrics relay runs locally;
the full detached training job logs W&B remotely.

**Local pretraining / preparation:**

```sh
uv run --extra pretrain python -m training.pretrain --prepare-only
uv run --extra pretrain python -m training.pretrain --device cuda --precision bf16
```

**Inference from a downloaded/exported checkpoint configuration:**

```sh
uv run python -m generation.inference --config path/to/config.json "Once upon a time"
```

**Sopranos continued pretraining using the saved TinyStories tokenizer:**

```sh
uv run python -m tokenizer.tokenizer --config configs/cpt.json --encode-only
uv run python -m training.cpt --config configs/cpt.json --init-from path/to/last.pt
```

CPT defaults to LR 5e-5 and at most 10 epochs with validation early stopping.
Reuse the exact pretrained tokenizer. [CPT workflow](docs/tinystories.md#sopranos-continued-pretraining-later).

**Response-only supervised fine-tuning:**

```sh
uv run python -m data.build_sft
OMP_NUM_THREADS=4 uv run python -m training.sft --config configs/sft.json
```

The default SFT output directory already contains a completed local run. Choose a
fresh `paths.checkpoint` in a copied config before training again. See the
[SFT guide](docs/sft.md) for checkpoint selection and the required inference prompt.

**Legacy checkpoint evaluation and ablations:**

```sh
uv run python -m evaluation.evaluate --config configs/default.json
uv run --extra study python -m study.run
```

[Completed pilot report](study/results/report.md) · [Study implementation](study/README.md)

**Local tests:**

```sh
uv run python -m unittest discover -s tests
uv run python -m unittest study.test_study
```

CUDA BF16 execution tests are skipped when no supported CUDA GPU is available.
The earlier full-size L4 smoke run verified the remote BF16 training path.

## Checkpoints and limitations

Modal checkpoints live on Volume `sopranosgpt-training`, under
`/artifacts/pretraining/<run-id>/`, and survive container shutdown. The tokenizer,
complete training cache, model configuration and metrics are persisted too.
Weights and optimizer state are saved; exact interrupted-run resume and a
TinyStories checkpoint-initialization CLI are not implemented. Use a new run ID
for a fresh run; changing local files does not alter a running remote job.

Paths in JSON are relative to that JSON file. All root JSON configurations have
moved into `configs/`, with their paths adjusted to preserve artifact locations.
Older root-level commands are replaced by the module commands above.

## Mixture of experts

Use [configs/tinystories_moe.json](configs/tinystories_moe.json) for the separate
4-expert, top-2 example. [MoE configuration and launch instructions](docs/moe.md)
cover local training, Modal selection, and expert-width semantics.

## 84M multi-domain MoE experiment

[Expertogenesis migration plan](docs/expertogenesis-migration.md) maps custom
components to standard PyTorch/Hugging Face replacements and specifies the
8-layer, 16-expert/top-4 model and five-domain data plan. RMSNorm, softmax and SDPA now use standard PyTorch implementations. The separate
84M architecture and multi-domain trainer are implemented in `moe_model/` and
`cloud/moe_pretrain.py`; see the training guide below. Source annotations use `STANDARD REPLACEMENT`, `NEW EXPERIMENT`,
and `KEEP DEFAULT`/`KEEP CUSTOM` markers.

## Standard PyTorch primitives and older checkpoints

Dense and MoE attention use `torch.nn.functional.scaled_dot_product_attention`
with causal masking and zero attention dropout in evaluation mode. Normalization
uses `torch.nn.RMSNorm(d, eps=1e-6)`. The existing Q/K/V/output projections,
expert routing, model dimensions, positions and tied embeddings are retained.

Use `config.load_weights` (as inference/CPT already do) for older checkpoints:
it maps custom RMSNorm `gamma` parameters to native RMSNorm `weight` parameters.
A direct `model.load_state_dict` on an old state dictionary needs the same key
migration. Optimizer state formats and tokenizer mappings were not changed by
this migration. Fused attention kernels can produce small numerical differences.

### Five-domain MoE pilot

The separate [MoE training guide](docs/expertogenesis-training.md) covers the
84.4M-parameter, top-4-of-16 model, five-domain data preparation, detached Modal
launcher, W&B metrics, and persistent checkpoints. Its configuration is
[`configs/expertogenesis.json`](configs/expertogenesis.json); launch with
`./scripts/run_moe_pilot.sh`.

### Looped five-domain MoE

[Looped configuration](configs/expertogenesis_looped.json): 8 shared layers × 3
passes = 24 effective layers, 16 experts/top-4 and 84.4M unique parameters.
[Training and routing diagnostics](docs/expertogenesis-training.md#looped-five-domain-experiment)
cover the separate experiment. Launch its smoke-then-pilot workflow with
`./scripts/run_moe_pilot.sh --looped`.


### Standalone routing research

New attention/expert recurrence experiments live in the private
[LoopedMoE repository](https://github.com/ehersch/LoopedMoE), alongside this project
at `../LoopedMoE`. [Extraction details](docs/looped-moe-extraction.md) describe
what moved into the standalone project. Historical MoE workflows remain here
for compatibility and reproducibility.
