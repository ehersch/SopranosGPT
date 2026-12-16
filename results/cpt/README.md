# Sopranos continued pretraining

[Training loss and validation BPB curves](training_curves.png) were rendered from
`training.md` without smoothing. Restarted epoch counters are joined into six
overall epochs across the two runs. Training points are logged minibatches, not epoch
averages. Training loss and validation BPB have different units and separate axes.

| Epoch | Validation BPB |
|---|---:|
| 1 | 1.9911 |
| 2 | 1.9370 |
| 3 | 1.9035 |
| 4 | 1.8789 |
| 5 | 1.8638 |
| 6 | 1.8491 |

Validation BPB improved at each evaluation. Epoch 6 is the best observed checkpoint;
these logs do not contain an untouched test evaluation or a pre-CPT baseline.

Checkpoints are local:

- `checkpoints/sopranos_cpt/best.pt`: best validation BPB (overall epoch 6).
- `checkpoints/sopranos_cpt/last.pt`: weights at the end of training.

They contain model weights only, not optimizer state for exact training resume.
Use `configs/cpt.json` and the matching original TinyStories tokenizer in
`data/sopranos_cpt/vocab_4096/tokenizer.pkl`.

From the repository root, run interactive inference:

```sh
OMP_NUM_THREADS=4 uv run python -m generation.inference \
  --config configs/cpt.json \
  --checkpoint checkpoints/sopranos_cpt/best.pt \
  --max-new-tokens 120 --temperature 0.8 --seed 42
```

It asks for a prompt. Try `Tony: What happened to the money?` or a short dialogue
prefix. For an explicit multiline prompt in zsh/bash:

```sh
OMP_NUM_THREADS=4 uv run python -m generation.inference \
  $'Tony: What happened to the money?\nChristopher:' \
  --config configs/cpt.json \
  --checkpoint checkpoints/sopranos_cpt/best.pt \
  --max-new-tokens 120 --seed 42
```

This model continues text; CPT did not make it an instruction-following chatbot.
No Modal job is needed to use these local checkpoints.
