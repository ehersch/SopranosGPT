"""Render the three training stages from preserved local logs; no network required."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PRETRAIN = ROOT / 'pretrain/tinystories-20261213-212225-017a1b'


def main():
    pretrain = [json.loads(line) for line in (PRETRAIN / 'history.jsonl').read_text().splitlines() if line.strip()]
    cpt = json.loads((ROOT / 'cpt/metrics.json').read_text())
    sft = [json.loads(line) for line in (ROOT / 'sft/metrics.jsonl').read_text().splitlines() if line.strip()]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), layout='constrained')
    specifications = [
        (axes[0, 0], pretrain, 'optimizer_step', 'train_loss', 'TinyStories training', 'Optimizer update', 'Nats / token'),
        (axes[1, 0], pretrain, 'optimizer_step', 'validation_bpb', 'TinyStories validation', 'Optimizer update', 'Bits / byte'),
        (axes[0, 1], cpt['training'], 'global_step', 'loss', 'Sopranos CPT training', 'Update across both runs', 'Nats / token'),
        (axes[1, 1], cpt['validation'], 'epoch', 'bpb', 'Sopranos CPT validation', 'Completed epoch across both runs', 'Bits / byte'),
        (axes[0, 2], sft, 'step', 'train_response_loss', 'Response-only SFT training', 'Optimizer update', 'Nats / supervised token'),
        (axes[1, 2], [dict(epoch=r['epoch'], **r['validation']) for r in sft if 'validation' in r], 'epoch', 'response_loss', 'Response-only SFT validation', 'Completed epoch (0 = CPT initialization)', 'Nats / supervised token'),
    ]
    counts = {}
    for ax, rows, xkey, ykey, title, xlabel, ylabel in specifications:
        points = sorted((r[xkey], r[ykey]) for r in rows if r.get(xkey) is not None and r.get(ykey) is not None)
        if not points:
            raise ValueError(f'No observations for {title}')
        ax.plot(*zip(*points), lw=1.2, marker='.' if len(points) < 20 else None)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.25)
        counts[title] = len(points)
    axes[0, 0].set_yscale('log')
    axes[0, 0].set_ylabel('Nats / token (log scale)')
    axes[0, 1].axvline(1446, color='gray', ls='--', alpha=.6, label='Second CPT run starts')
    axes[0, 1].legend()
    best_epoch = json.loads((ROOT / 'sft/summary.json').read_text())['best_epoch']
    axes[1, 2].axvline(best_epoch, color='green', ls='--', alpha=.6, label=f'Saved best: epoch {best_epoch}')
    axes[1, 2].legend()
    fig.suptitle('SopranosGPT learning curves — raw logged observations, no smoothing')
    for extension in ('png', 'svg'):
        fig.savefig(ROOT / f'learning_curves.{extension}', dpi=180)
    plt.close(fig)
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
