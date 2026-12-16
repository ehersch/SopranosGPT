# Training results

![Learning curves](learning_curves.png)

The overview uses preserved local logs, with raw logged points and no smoothing.
Each column represents a separate training objective and dataset. Lower loss/BPB
is better; differences between columns do not measure stage-to-stage improvement.
TinyStories training loss uses a log scale to retain the large initial loss.

| Stage | Measurements and artifacts | Interpretation |
| --- | --- | --- |
| TinyStories | [Full export](pretrain/tinystories-20261213-212225-017a1b/README.md) | Training cross-entropy and held-out whole-text BPB |
| Sopranos CPT | [Run details](cpt/README.md) | Validation BPB falls from 1.9911 to 1.8491 over six epochs |
| Response-only SFT | [Run details](sft/README.md) | Best validation response loss 1.4459 at epoch 1; epoch 2 rises to 1.4547 |
| SFT diagnostics | [Report](sft_diagnosis/README.md) | Content/marker metrics, context controls and fixed-prompt generations |

CPT points come from `cpt/metrics.json`, parsed from the console transcript by
`cpt/plot_training.py`. The second three-epoch run resets its epoch counter;
the overview joins the counters and marks the boundary at update 1446. This is
continued training, not an exact optimizer-state resume. CPT training points are
logged minibatches, not epoch averages.

SFT uses `sft/metrics.jsonl`, copied from the checkpoint directory. Epoch 0 is the
CPT initialization baseline. Response metrics include the end-of-reply delimiter
and must not be compared directly with whole-text BPB. The diagnostic report
shows that strong marker prediction accounts for part of the apparent accuracy;
these curves alone do not establish conversational quality.

Rebuild the overview from the repository root without W&B credentials or model weights:

```sh
uv run --extra study python results/plot_learning_curves.py
```

Outputs: `learning_curves.png` and `learning_curves.svg`. The script reads the
preserved TinyStories history, CPT metrics and SFT metrics/summary. For detailed
CPT figures run `results/cpt/plot_training.py`; the SFT plot script additionally
requires the local best checkpoint. These reports do not include a final test evaluation.
