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
