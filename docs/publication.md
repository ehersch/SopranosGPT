# Preparing SopranosGPT for publication

The project scope is a dense 10.65M-parameter model: TinyStories pretraining,
Sopranos continued pretraining, and response-only supervised fine-tuning.
MoE research is maintained separately in [LoopedMoE](https://github.com/ehersch/LoopedMoE).

## Remaining release work

- Run one final evaluation on the untouched test split after fixing checkpoint
  selection and evaluation settings. Report whole-text and response-only metrics
  separately, including content-token metrics distinct from reply delimiters.
- Save a fixed prompt set and generations from the pretrained, CPT and SFT
  checkpoints with identical sampling settings. Include failures and avoid
  selecting only successful responses.
- Document how to obtain or rebuild the exact tokenizer and checkpoints. Verify
  generation from a fresh checkout with the documented artifact paths.
- Choose a source-code license and decide which weights or data can be
  distributed. Do not assume transcript text or checkpoints are covered by the
  code license. Keep credentials, downloaded corpora and weights outside Git.
- Update the README with the final test report, representative samples, artifact
  availability and measured limitations before making a release.

## Offline checks

```sh
uv sync --extra study --extra pretrain --extra cloud
uv run python -m unittest discover -s tests
uv run python -m unittest study.test_study
uv run --extra study python results/plot_learning_curves.py
```

These checks do not launch remote training. Historical Modal commands document
the original workspace; configure your own profile, secret and Volume before use.

## Cleanup verification (December 18, 2026)

- Dense workflow suite: 27 tests ran, with two CUDA-only skips.
- Dense scope/migration checks: two tests passed.
- Vocabulary/backbone study checks: four tests passed.
- Learning-curve regeneration completed from saved metrics without weights.
- Lockfile refreshed after removing the MoE-only dependency extra.

No new training or final test-set evaluation was performed during this cleanup.
