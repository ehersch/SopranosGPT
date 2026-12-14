"""Create CSV tables, publication-ready plots, and a readable study report."""
import argparse
import csv
import json
from pathlib import Path


def report(output):
    summaries = [json.loads(path.read_text()) for path in sorted(output.glob('*/summary.json'))]
    if not summaries:
        raise ValueError('No completed runs to report')
    rows = []
    for summary in summaries:
        counts = summary['parameters']
        rows.append({'run': summary['run'], 'vocab_size': summary['vocab_size'],
                     **counts, 'token_embedding_fraction': counts['token_embeddings']/counts['total'],
                     'backbone_fraction': counts['backbone']/counts['total'], 'val_bpb': summary['final_val_bpb'], 'test_bpb': summary['final_test_bpb'],
                     'flops': summary['actual_flops'], 'budget_fraction': summary['budget_fraction'],
                     'steps': summary['steps'], 'equivalent_epochs': summary['equivalent_epochs'],
                     'train_bytes_per_token': summary['tokenizer_stats']['train']['bytes_per_token'],
                     'tokens_per_second': summary['tokens_per_second'],
                     'training_seconds': summary['training_seconds'],
                     'estimated_bytes_per_second': summary['tokens_per_second'] * summary['tokenizer_stats']['train']['bytes_per_token']})
    with (output / 'summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reference = next((r['total'] for r in rows if r['run'] == 'A1'), None)
    lines = ['# Sopranos vocabulary/backbone ablation', '',
             'Single-seed, short-budget pilot. These results characterize early learning; they do not establish the best allocation after convergence.', '',
             '| Run | Vocab | Parameters | Difference from A1 | Final validation BPB | Test BPB | Training epochs equivalent |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        difference = f'{100*(row["total"]/reference-1):+.2f}%' if reference else 'n/a'
        lines.append(f'| {row["run"]} | {row["vocab_size"]} | {row["total"]:,} | {difference} | {row["val_bpb"]:.4f} | {row["test_bpb"]:.4f} | {row["equivalent_epochs"]:.3f} |')
    winner = min(rows, key=lambda row: row['val_bpb'])
    comparison = ''
    lookup = {row['run']: row for row in rows}
    if 'A1' in lookup and 'B3' in lookup:
        delta = lookup['B3']['val_bpb'] - lookup['A1']['val_bpb']
        comparison = (f'A1 versus B3 is the closest parameter-matched comparison: '
                      f'B3 changes final validation BPB by {delta:+.4f} (negative favors B3). '
                      'This single-seed pilot cannot establish statistical significance or the converged ranking.')
    lines += ['', f'Lowest final validation BPB in this pilot: **{winner["run"]} ({winner["val_bpb"]:.4f})**.', '', comparison, '',
              '## Method and interpretation', '',
              '- BPEs are independently fitted on the same cleaned training text. Frozen source split hashes are in `splits.json`; byte counts include UTF-8 and line breaks.',
              '- BPB = sum of target negative log probabilities / (ln(2) × exact target UTF-8 bytes). Every evaluation token is counted once, including the first token and final partial window.',
              '- Evaluation uses disjoint 256-token blocks, conditioning each first target on the previous token (a fixed newline for the first block). Positions reset per block. Context length in bytes varies by tokenizer.',
              '- Training BPB is evaluated without dropout on the same fixed training-text prefix across tokenizers; validation uses the full split. This is a diagnostic subset, not full training loss.',
              '- A1 defines the shared budget. Other runs stop at the largest whole batch step not exceeding that budget. See actual budget fractions in summary.csv.',
              '- Estimated training FLOPs include dense projections, both MLP matrices, full quadratic attention products, output logits, and approximately two forward passes of backward work. Softmax, activation, normalization, optimizer work, embedding lookup, evaluation, and tokenizer fitting are excluded. Estimates are comparative, not hardware counters.',
              '- AdamW, fixed learning rate, dropout, seed, batch size, and token context are shared. All models start from scratch; the previous model.pt is not reused.',
              '- Throughput measures training steps including input transfer and optimizer work, excluding evaluation, tokenization, generation, and checkpoint I/O. CPU thread count and software versions are saved.',
              '- Throughput is a single wall-clock measurement on a shared CPU; background load can affect it, so it is not a stable architecture speed ranking.',
              '- Parameter totals count tied token embeddings once. Positional embeddings and output bias are reported separately from the transformer backbone.',
              '- B1 and B2 are approximate parameter matches; B3 is the closest control for A1. A-series changes total capacity as vocabulary changes, so it does not isolate tokenization independently of parameter count.',
              '- Existing model initialization is preserved. It produces unusually large initial losses, so short-budget rankings can reflect optimization transients.',
              '- Samples use identical prompts, sampling settings, seed, and generated token counts; generated byte counts differ across vocabularies.',
              '- Test BPB is measured on final-budget checkpoints and is not used to pick the best checkpoint. Best checkpoints use validation BPB. Do not tune subsequent experiments on test results.',
              '- For stronger conclusions, repeat across several seeds and larger compute budgets. Do not compare per-token perplexity or cross-entropy across tokenizers.', '',
              '## Figures', '',
              '![Validation BPB versus compute](validation_bpb.png)', '',
              '![Training and validation BPB](learning_curves.png)', '',
              '![Validation BPB after initialization](validation_bpb_zoom.png)', '',
              '![Training and validation after initialization](learning_curves_zoom.png)', '',
              '![Validation BPB versus vocabulary](vocabulary_bpb.png)', '',
              '![Tokenizer compression](compression.png)', '',
              '![Parameter allocation](parameters.png)', '',
              '![Training throughput](throughput.png)', '',
              '## Final-checkpoint continuations', '']
    for summary in summaries:
        lines += [f'### {summary["run"]}', '']
        for sample in json.loads((output / summary['run'] / 'samples.json').read_text()):
            lines += ['```text', sample['text'], '```', '']
    (output / 'report.md').write_text('\n'.join(lines))
    plot(output, summaries)
    print(f'Report: {output / "report.md"}', flush=True)


def plot(output, summaries):
    import os
    import tempfile
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sopranos-matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "sopranos-cache"))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'figure.dpi': 140, 'axes.spines.top': False, 'axes.spines.right': False})

    def save(fig, name):
        fig.tight_layout()
        for extension in ('png', 'svg'):
            fig.savefig(output / f'{name}.{extension}')
        plt.close(fig)

    histories = {s['run']: json.loads((output / s['run'] / 'history.json').read_text()) for s in summaries}
    fig, ax = plt.subplots(figsize=(8, 5))
    for summary in summaries:
        history = histories[summary['run']]
        ax.plot([r['flops']/1e12 for r in history], [r['val_bpb'] for r in history], marker='.', label=summary['run'])
    ax.set(xlabel='Estimated cumulative training FLOPs (trillions)', ylabel='Validation bits per byte', title='Validation BPB at a shared compute budget')
    ax.legend(ncol=3)
    save(fig, 'validation_bpb')
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for ax, summary in zip(axes.flat, summaries):
        history = histories[summary['run']]
        x = [r['flops']/1e12 for r in history]
        ax.plot(x, [r['train_bpb'] for r in history], label='Training prefix')
        ax.plot(x, [r['val_bpb'] for r in history], label='Full validation')
        ax.set(title=summary['run'], xlabel='Training FLOPs (trillions)', ylabel='Bits per byte')
        ax.legend(fontsize=8)
    save(fig, 'learning_curves')
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for ax, summary in zip(axes.flat, summaries):
        history = histories[summary['run']][1:]
        x = [r['flops']/1e12 for r in history]
        ax.plot(x, [r['train_bpb'] for r in history], label='Training prefix')
        ax.plot(x, [r['val_bpb'] for r in history], label='Full validation')
        ax.set(title=summary['run'], xlabel='Training FLOPs (trillions)', ylabel='Bits per byte')
        ax.legend(fontsize=8)
    save(fig, 'learning_curves_zoom')
    # The initialization loss is unusually large with this model's existing
    # tied-embedding initialization. A second view shows the learned region.
    fig, ax = plt.subplots(figsize=(8, 5))
    for summary in summaries:
        history = histories[summary['run']][1:]
        ax.plot([r['flops']/1e12 for r in history], [r['val_bpb'] for r in history], marker='.', label=summary['run'])
    ax.set(xlabel='Training FLOPs (trillions)', ylabel='Validation bits per byte', title='Validation BPB after the first evaluation interval')
    ax.legend(ncol=3)
    save(fig, 'validation_bpb_zoom')
    fig, ax = plt.subplots(figsize=(7, 5))
    for series, marker in [('A', 'o'), ('B', 's')]:
        group = sorted((s for s in summaries if s['run'].startswith(series)), key=lambda s: s['vocab_size'])
        ax.scatter([s['vocab_size'] for s in group], [s['final_val_bpb'] for s in group], marker=marker, label=series+' series')
        for s in group:
            ax.annotate(s['run'], (s['vocab_size'], s['final_val_bpb']), xytext=(5, 5), textcoords='offset points')
    ax.set(xlabel='Vocabulary size', ylabel='Final validation bits per byte', title='Final BPB at matched estimated compute', xticks=[512,1024,2048])
    ax.legend()
    save(fig, 'vocabulary_bpb')
    fig, ax = plt.subplots(figsize=(7, 5))
    unique = {s['vocab_size']:s['tokenizer_stats'] for s in summaries}
    sizes = sorted(unique)
    x = np.arange(len(sizes))
    for i, split in enumerate(['train', 'val', 'test']):
        ax.bar(x + (i-1)*.25, [unique[size][split]['bytes_per_token'] for size in sizes], width=.25, label=split)
    ax.set(xticks=x, xticklabels=sizes, xlabel='Vocabulary size', ylabel='UTF-8 bytes per token', title='Tokenizer compression')
    ax.legend()
    save(fig, 'compression')
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(summaries)); bottom = np.zeros(len(summaries))
    for key, label in [('token_embeddings','Tied token embeddings'),('backbone','Transformer backbone'),('positional_embeddings','Positional embeddings'),('output_bias','Output bias')]:
        values = np.array([s['parameters'][key] for s in summaries])
        ax.bar(x, values, bottom=bottom, label=label)
        bottom += values
    ax.set(xticks=x, xticklabels=[s['run'] for s in summaries], ylabel='Parameters', title='Actual parameter allocation (tied weights counted once)')
    ax.legend(fontsize=8)
    save(fig, 'parameters')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar([s['run'] for s in summaries], [s['tokens_per_second'] for s in summaries])
    axes[0].set(ylabel='Tokens per second', title='Measured training throughput')
    axes[1].bar([s['run'] for s in summaries],
                [s['tokens_per_second'] * s['tokenizer_stats']['train']['bytes_per_token'] for s in summaries])
    axes[1].set(ylabel='Estimated UTF-8 bytes per second', title='Using full-corpus mean bytes per token')
    save(fig, 'throughput')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path, nargs='?', default=Path(__file__).with_name('results'))
    report(parser.parse_args().output)
