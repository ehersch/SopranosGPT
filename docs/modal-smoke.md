# Modal + W&B smoke test

Run a short GPU integration test of the full TinyStories model:

```sh
uv run --extra pretrain --extra cloud modal run cloud/smoke.py
```

`configs/modal_smoke.json` chooses one **L4 (24 GB)**, 10 optimizer updates, a small
validation sample, the W&B project, and the persistent Modal Volume. Modal
currently does not offer RTX 4090 as a selectable GPU. The L4 was selected for
this smoke test; there is no automatic substitution or multi-GPU allocation.

The model, context length, optimizer, BF16 autocast and 32768-token effective
batch are taken from `configs/tinystories.json` unchanged. Only data preparation and
run length are reduced: BPE fits on 2000 training stories, the shuffle buffer
is 256, validation uses 16 stories, and the run stops after 10 updates. With
only 10 updates, `int(0.02 * 10)` warmup updates rounds to zero; this is an
integration test, not a training-quality experiment. The smoke tokenizer uses
a separate directory from the full-pretraining tokenizer.

Live metrics stream from Modal to the local client, which logs them to W&B:

- `train_loss`
- `validation_bpb`
- `learning_rate`
- `tokens_seen`
- `train_tokens_per_second` (optimizer-update compute only)
- `gpu_memory_mb`

The x-axis is `optimizer_step`. The local client uses your existing W&B login
or `WANDB_API_KEY`; **the W&B key is not uploaded to Modal**. Modal uses your
normal Modal login. Keep the local CLI process running while it relays metrics.
The GPU does not make W&B requests or receive a W&B API key.

```sh
uv run --extra cloud modal token new          # only if Modal login is missing
uv run --extra cloud wandb login             # only if W&B login is missing
uv run --extra pretrain --extra cloud modal run cloud/smoke.py --steps 10
```

An optional `--project your-project --entity your-team` selects another W&B
workspace. Steps are bounded to 1–50 to avoid accidentally launching full
pretraining. The GPU function timeout is 900 seconds. First-run image building
and public-dataset access can take longer than the actual training updates.

Checkpoints, tokenizer, input/exported configs, and remote metrics are persisted
on Volume `sopranosgpt-training` under `/artifacts`. The Volume is committed on
success and failure. Smoke checkpoints live under `/artifacts/smoke/<run-id>/`.
The remote test verifies the final update count, BF16 mode and FP32 weights and
optimizer moments before reporting success.

The local result is written to `artifacts/smoke-result.json` and to a unique folder under
`artifacts/smoke-runs/`. It includes the W&B URL, remote checkpoint path, GPU, final BPB,
and token count. Live metric rows are also saved locally in that run folder.

To download a checkpoint (remove the `/artifacts` mount prefix):

```sh
uv run --extra cloud modal volume get sopranosgpt-training smoke/<run-id>/last.pt ./smoke-last.pt
```

No Sopranos text, existing model checkpoints, local credential files, or full
workspace directories are uploaded. The image includes only the selected
Python source directories/files and TinyStories/smoke configs. The remote
container obtains the public TinyStories data itself.
