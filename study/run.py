"""Run the six vocabulary/backbone ablations: python -m study.run."""
import argparse
import hashlib
import json
import os
import pickle
import platform
import sys
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config import get_device
from generation.inference import generate
from model.model import SopranosGPT
from optim.adamw import AdamW
from tokenizer.tokenizer import decode, encode, pre_tokenizer
from study.data import evaluate, prepare, windows
from study.metrics import parameter_counts, training_flops


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--runs', nargs='+', help='Subset of run names; existing completed runs are reused')
    args = parser.parse_args()
    config_path = args.config.resolve()
    raw_config = json.loads(config_path.read_text())
    for key in ('threads', 'context_len', 'batch_size', 'reference_steps', 'eval_points', 'train_eval_bytes'):
        if type(raw_config[key]) is not int or raw_config[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if 'A1' not in raw_config['runs']:
        raise ValueError('A1 is required as the reference compute budget')
    config = dict(raw_config)
    output = config_path.parent / config['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(json.dumps(raw_config, sort_keys=True).encode()).hexdigest()
    saved = output / 'study_config.json'
    if saved.exists() and json.loads(saved.read_text()) != raw_config:
        raise ValueError('Configuration changed; choose a new output_dir')
    saved.write_text(json.dumps(raw_config, indent=2))
    config['data_dir'] = config_path.parent / config['data_dir']
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    device = get_device(config['device'])
    sources = [*Path(__file__).resolve().parent.glob('*.py'),
               *Path(__file__).resolve().parent.parent.joinpath('model').glob('*.py'),
               Path(__file__).resolve().parent.parent / 'tokenizer/tokenizer.py',
               Path(__file__).resolve().parent.parent / 'optim/adamw.py']
    source_hashes = {str(path.relative_to(Path(__file__).resolve().parent.parent)):
                     hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    (output / 'implementation.json').write_text(json.dumps(source_hashes, indent=2))
    texts = prepare(config, output)
    if args.prepare_only:
        return
    (output / 'environment.json').write_text(json.dumps({'torch': torch.__version__,
        'numpy': np.__version__, 'python': sys.version, 'platform': platform.platform(),
        'device': str(device), 'threads': torch.get_num_threads(),
        'deterministic_algorithms': True}, indent=2))
    context, batch = config['context_len'], config['batch_size']
    budget = training_flops(config['runs']['A1'], context, batch) * config['reference_steps']
    for name in args.runs or config['runs']:
        run = config['runs'][name]
        directory = output / name
        directory.mkdir(exist_ok=True)
        if (directory / 'summary.json').exists():
            print(f'{name}: already completed', flush=True)
            continue
        seed_all(config['seed'])
        model = SopranosGPT(**run, context_len=context, seq_len=context, dropout=config['dropout']).to(device)
        inference_config = {
            'model': {key: value for key, value in run.items() if key != 'vocab_size'},
            'tokenizer': {'vocab_size': run['vocab_size'],
                          'output_dir': os.path.relpath(output / 'tokenizers' / str(run['vocab_size']), directory)},
            'training': {'epochs': 1, 'batch_size': config['batch_size'], 'log_interval': 100},
            'optimizer': config['optimizer'], 'device': str(device),
            'inference': {'max_new_tokens': config['generation_tokens'], 'temperature': 0.8, 'top_k': 50},
            'paths': {'data_dir': os.path.relpath(config['data_dir'], directory), 'checkpoint': 'final.pt'}}
        inference_config['model'].update(context_len=context, dropout=config['dropout'])
        (directory / 'inference_config.json').write_text(json.dumps(inference_config, indent=2))
        counts = parameter_counts(model)
        step_flops = training_flops(run, context, batch)
        steps = int(budget // step_flops)
        if steps < 1:
            raise ValueError('FLOP budget is too small for a training step')
        token_dir = output / 'tokenizers' / str(run['vocab_size'])
        with (token_dir / 'tokenizer.pkl').open('rb') as file:
            tokenizer = pickle.load(file)
        vocab = tokenizer['vocab']
        train_ids = np.fromfile(token_dir / 'train.bin', dtype=np.uint16)
        val_ids = np.fromfile(token_dir / 'val.bin', dtype=np.uint16)
        train_text = texts['train'].encode()[:config['train_eval_bytes']].decode('utf-8', errors='ignore')
        train_eval_ids = np.asarray(encode(pre_tokenizer(train_text), tokenizer['merges']), dtype=np.uint16)
        optimizer = AdamW(model.parameters(), **config['optimizer'])
        rng = np.random.default_rng(config['seed'])
        available = np.arange(0, len(train_ids) - context + 1, context)
        if len(available) < batch:
            raise ValueError('Training corpus must contain at least one full batch')
        order, cursor = rng.permutation(available), 0
        evaluation_steps = set(np.linspace(0, steps, config['eval_points'] + 1, dtype=int))
        history, training_seconds = [], 0.
        best = float('inf')
        print(f'{name}: {counts}, {steps} steps, {steps*step_flops:.4g} FLOPs', flush=True)
        for step in range(steps + 1):
            if step in evaluation_steps:
                # Evaluation must not change the training dropout random stream.
                state = torch.get_rng_state()
                train_metrics = evaluate(model, train_eval_ids, vocab, context, batch, device)
                val_metrics = evaluate(model, val_ids, vocab, context, batch, device)
                torch.set_rng_state(state)
                row = {'step': step, 'flops': step * step_flops, 'train_bpb': train_metrics['bpb'],
                       'val_bpb': val_metrics['bpb'], 'training_seconds': training_seconds}
                history.append(row)
                (directory / 'history.json').write_text(json.dumps(history, indent=2))
                checkpoint = {'model': model.state_dict(), 'architecture': run, 'context_len': context,
                              'dropout': config['dropout'], 'step': step, 'flops': step * step_flops,
                              'seed': config['seed'], 'study_signature': signature}
                if val_metrics['bpb'] < best:
                    best = val_metrics['bpb']
                    torch.save(checkpoint, directory / 'best.pt')
                print(f'{name} step {step}/{steps}: train BPB {row["train_bpb"]:.4f}, val BPB {row["val_bpb"]:.4f}', flush=True)
            if step == steps:
                break
            if cursor + batch > len(order):
                order, cursor = rng.permutation(available), 0
            starts = order[cursor:cursor + batch]
            cursor += batch
            model.train()
            synchronize(device)
            start = time.perf_counter()
            x, y = windows(train_ids, starts, context, device)
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, run['vocab_size']), y.reshape(-1))
            loss.backward()
            optimizer.step()
            synchronize(device)
            training_seconds += time.perf_counter() - start
        torch.save(checkpoint, directory / 'final.pt')
        test_ids = np.fromfile(token_dir / 'test.bin', dtype=np.uint16)
        test_metrics = evaluate(model, test_ids, vocab, context, batch, device)
        samples = []
        for prompt in config['prompts']:
            seed_all(config['seed'])
            tokens = torch.tensor([encode(pre_tokenizer(prompt), tokenizer['merges'])], device=device)
            generated = generate(model, tokens, config['generation_tokens'], 0.8, 50)
            samples.append({'prompt': prompt, 'text': decode(generated[0].tolist(), vocab)})
        (directory / 'samples.json').write_text(json.dumps(samples, indent=2))
        stats = json.loads((token_dir / 'stats.json').read_text())
        summary = {'run': name, **run, 'parameters': counts, 'steps': steps,
                   'budget_flops': budget, 'actual_flops': steps * step_flops,
                   'budget_fraction': steps * step_flops / budget,
                   'final_val_bpb': history[-1]['val_bpb'], 'best_val_bpb': best,
                   'final_test_bpb': test_metrics['bpb'], 'training_seconds': training_seconds,
                   'tokens_per_second': steps * batch * context / training_seconds,
                   'training_token_presentations': steps * batch * context,
                   'equivalent_epochs': steps * batch * context / len(train_ids),
                   'tokenizer_stats': stats}
        (directory / 'summary.json').write_text(json.dumps(summary, indent=2))
    from study.report import report
    report(output)


if __name__ == '__main__':
    main()
