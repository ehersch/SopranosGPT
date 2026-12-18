# Detached full TinyStories pretraining on Modal

This launcher is prepared but has **not been run or deployed**.

## One-time W&B setup

Detached live W&B logging must run inside Modal: the smoke test's local relay
cannot upload metrics after your terminal disconnects. In Modal's Secrets
dashboard, select workspace **flappy**, environment **main**, and create a Secret
named **sopranosgpt-wandb** containing `WANDB_API_KEY`. If your account uses a
custom W&B API host, also set `WANDB_BASE_URL` in that Secret.

Create it yourself in the dashboard; no script reads or copies your local
credential into Modal. The launcher only references the named Secret. Missing
credentials cause Modal to reject the launch rather than quietly disabling
tracking. Project/entity are configured in `configs/modal_pretrain.json`.

## Launch when ready

```sh
./scripts/run_full_pretrain.sh
```

Equivalent explicit command:

```sh
uv run --extra pretrain --extra cloud modal run \
  --profile flappy --detach cloud/pretrain.py::full_run
```

The `flappy` profile selects the workspace used by the successful smoke test.
`--detach` keeps the remote workflow running after the terminal disconnects.
This is a normal remote entrypoint, not a client-side generator/metric relay.
The CLI may continue displaying logs; disconnecting it does not cancel the
remote detached run. Use the Modal dashboard to stop it intentionally.

Optional human-readable run ID:

```sh
./scripts/run_full_pretrain.sh --run-id tinystories-12l-4096-first
```

Each default run gets a unique ID. Existing checkpoints are not overwritten;
reusing an ID is not a resume operation. Exact interrupted-training resume is
not implemented.

## What runs

1. A CPU function fits/reuses the 4096-entry tokenizer and prepares the **entire**
   TinyStories training split. No GPU is allocated to this preparation stage.
2. The training function starts on **one L4**, using the persistent prepared cache.
3. The model is initialized from scratch: **12 layers, dimension 256, 8 heads,
   MLP 1024, context 512, RMSNorm, tied embeddings, 10,654,976 parameters**.
4. Training performs one full dataset pass. Actual token counts determine the
   number of optimizer updates; there is no fixed 10000-step cap or smoke subset.
5. W&B runs remotely and logs independently of the local client.

Microbatch 16 × context 512 × accumulation 4 = 32768 tokens per full update.
BF16 autocast, FP32 weights/moments, LR 3e-4, 2% warmup, cosine decay to zero,
betas (0.9, 0.95), weight decay 0.1, and global gradient clipping 1.0 are retained.
Validation uses the configured held-out validation subset; it is never trained
on. Training coverage is the full training split, while BPE fitting uses the
configured 10000-story training sample.

For exact dataset reproducibility, pin `pretraining.revision` in
`configs/tinystories.json` to a Hugging Face commit before first preparation. The
full-training cache is separate from the smoke tokenizer/cache. Cached source
settings and tokenizer fingerprints are checked before reuse.

## Persistence and monitoring

Volume: **sopranosgpt-training**.

- `/artifacts/pretraining/<run-id>/input.json`: submitted configuration.
- `config.json`: exported model/tokenizer config and derived full schedule.
- `last.pt`, `best.pt`, `step_XXXXXXXX.pt`: checkpoints.
- `metrics.jsonl`: local-on-Volume training/validation history.
- `wandb_run.json`: W&B URL and run identifier.
- `result.json`: final checkpoint, token counts, GPU, BPB, and W&B URL.
- `/artifacts/tokenizers/...-full-fit10000/`: BPE and complete training token cache.

CPU preparation commits the completed cache. GPU training commits after every
checkpoint notification and at exit, including failures. Training and
validation metrics are sent directly to W&B; their Volume copy is included in
checkpoint commits. Watch the Modal logs for the W&B run URL.

The workflow, CPU preparation, and GPU stages have configurable **24-hour
maximum timeouts** and zero automatic retries. These are maximums, not promises
that the job will finish within them. Partial checkpoints survive if already
committed; a timed-out job cannot automatically resume. GPU compute stops when
the training function completes or is stopped.

Download the final checkpoint later (omit `/artifacts` from the Volume path):

```sh
uv run --extra cloud modal volume get sopranosgpt-training \
  pretraining/<run-id>/last.pt ./tinystories-last.pt
```

No local datasets, old checkpoints or credential files are included in the
image; selected source files/configurations are uploaded when **you** launch it.

## Checks without launching

```sh
python -m compileall -q cloud/pretrain.py cloud/pretrain_config.py
uv run python -m unittest discover -s tests
```

## Selecting another model configuration

`configs/modal_pretrain.json` has a `training_config` selector, defaulting to
`configs/tinystories.json`. Select another dense configuration to change the
model or training settings. MoE experiments live in
[LoopedMoE](https://github.com/ehersch/LoopedMoE).
