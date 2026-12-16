# Sopranos SFT curves

[Training and validation curves](training_curves.png), exported from
`checkpoints/sopranos_sft/metrics.jsonl`. Raw minibatch points are unsmoothed;
training epoch means are token-weighted. Epoch 0 is the initial CPT model.

Training stopped after epoch 2. The saved best
checkpoint is epoch 1, step 816. Use
`checkpoints/sopranos_sft/best.pt` for generation.

All response metrics include the supervised end-of-reply delimiter; high token
accuracy does not establish conversational quality. BPB here is response-only
and is not directly comparable to whole-transcript CPT BPB. Gradient norms
are measured before clipping, so values above 1 are expected.

Reproduce with `uv run --extra study python results/sft/plot_training.py`.
