"""Stream TinyStories, train the existing transformer, and save CPT-ready weights."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
from itertools import islice
from functools import lru_cache
import math
import json
from pathlib import Path
import pickle
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import build_model, get_device, load_config
# STANDARD REPLACEMENT: use torch.optim.AdamW in the new multi-domain trainer;
# this existing TinyStories path intentionally retains the custom optimizer.
from optim.adamw import AdamW
from training.tracking import experiment, log_metrics
from study.data import evaluate
from tokenizer.tokenizer import clean_text, encode, pre_tokenizer, train as train_bpe

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'tinystories.json'


# KEEP DEFAULT: HF datasets.load_dataset is already used below. The new experiment
# needs five dataset adapters, pinned revisions, train/validation splits and domain
# IDs, with a 20% TOKEN budget per domain (not merely equal document sampling).
def stories(config, split):
    """Re-open a streaming split; JSONL inputs support offline smoke tests."""
    settings = config['pretraining']
    local = settings.get(f'{split}_file')
    if local:
        with Path(local).open(encoding='utf-8') as file:
            for line in file:
                if line.strip():
                    yield json.loads(line)['text']
        return
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError('Install the pretrain extra: uv sync --extra pretrain') from error
    dataset = load_dataset(settings['dataset'], split=split,
                           revision=settings['revision'], streaming=True)
    if split == 'train':
        dataset = dataset.shuffle(seed=settings['seed'], buffer_size=settings['shuffle_buffer'])
    for item in dataset:
        yield item['text']


# STANDARD REPLACEMENT: load/train one saved HF fast tokenizer for all domains.
# Update inference, fingerprints and cache manifests together; this function and
# its callers currently assume the legacy pickle and encode/decode interfaces.
def get_tokenizer(config):
    path = config['paths']['tokenizer']
    size = config['tokenizer']['vocab_size']
    if path.exists():
        with path.open('rb') as file:
            tokenizer = pickle.load(file)
    else:
        # Weight repeated chunks without retaining a corpus-sized text list.
        chunks = Counter()
        for text in islice(stories(config, 'train'), config['pretraining']['tokenizer_train_stories']):
            chunks.update(pre_tokenizer(clean_text(text) + config['pretraining']['separator']))
        vocab, merges = train_bpe(chunks.elements(), size)
        tokenizer = {'vocab': vocab, 'merges': merges}
        if len(vocab) != size:
            raise ValueError('Insufficient training text for the requested tokenizer size')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as file:
            pickle.dump(tokenizer, file)
        temporary.replace(path)
    if set(tokenizer['vocab']) != set(range(size)):
        raise ValueError('Saved tokenizer vocabulary does not match the configuration')
    return tokenizer


# STANDARD REPLACEMENT: a packing Dataset/IterableDataset consumed by torch DataLoader.
# The domain-aware packing/token quotas remain project logic; DataLoader alone
# does not enforce equal token budgets or prevent train/validation leakage.
def training_batches(texts, tokenizer, context_len, batch_size, separator, device):
    """Pack stories into shifted fixed-context examples with one-token overlap."""
    buffer, inputs, targets = [], [], []
    for text in texts:
        buffer.extend(encode(pre_tokenizer(clean_text(text) + separator), tokenizer['merges']))
        while len(buffer) > context_len:
            inputs.append(buffer[:context_len])
            targets.append(buffer[1:context_len + 1])
            buffer = buffer[context_len:]
            if len(inputs) == batch_size:
                yield (torch.tensor(inputs, dtype=torch.long, device=device),
                       torch.tensor(targets, dtype=torch.long, device=device))
                inputs, targets = [], []
    if inputs:
        yield (torch.tensor(inputs, dtype=torch.long, device=device),
               torch.tensor(targets, dtype=torch.long, device=device))


def prepare_full_training(config, tokenizer):
    """Encode every training story once to a bounded-memory, reusable disk cache."""
    path = config['paths']['token_dir'] / 'tinystories_train.bin'
    manifest = path.with_suffix('.json')
    settings = config['pretraining']
    identity = {key: settings[key] for key in ('dataset', 'revision', 'seed', 'shuffle_buffer', 'separator')}
    identity['tokenizer_sha256'] = hashlib.sha256(config['paths']['tokenizer'].read_bytes()).hexdigest()
    if settings.get('train_file'):
        identity['local_source_sha256'] = hashlib.sha256(Path(settings['train_file']).read_bytes()).hexdigest()
    if path.exists() and manifest.exists():
        metadata = json.loads(manifest.read_text())
        if metadata['identity'] != identity:
            raise ValueError('Training cache source/tokenizer changed; choose a new tokenizer output directory')
        if path.stat().st_size != metadata['tokens'] * 2:
            raise ValueError('Incomplete training token cache; remove it and prepare again')
    else:
        @lru_cache(maxsize=100000)
        def encode_chunk(chunk):
            return tuple(encode([chunk], tokenizer['merges']))
        count, documents, buffer = 0, 0, []
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as file:
            for text in stories(config, 'train'):
                for chunk in pre_tokenizer(clean_text(text) + settings['separator']):
                    buffer.extend(encode_chunk(chunk))
                documents += 1
                if len(buffer) >= 1000000:
                    np.asarray(buffer, dtype=np.uint16).tofile(file)
                    count += len(buffer)
                    buffer.clear()
                    print(f'Encoded {documents:,} training stories; {count:,} tokens', flush=True)
            np.asarray(buffer, dtype=np.uint16).tofile(file)
            count += len(buffer)
        if count < 2:
            temporary.unlink()
            raise ValueError('Training split needs at least two tokens')
        temporary.replace(path)
        metadata = {'identity': identity, 'tokens': count, 'stories': documents}
        manifest.write_text(json.dumps(metadata, indent=2))
    print(f'Full training split: {metadata["stories"]:,} stories, {metadata["tokens"]:,} tokens', flush=True)
    return np.memmap(path, dtype=np.uint16, mode='r')


# STANDARD REPLACEMENT: map-style Dataset over memory-mapped blocks + DataLoader.
# Preserve the final partial window, token-count loss weighting, and domain IDs.
def cached_batches(ids, context_len, batch_size, device):
    """Predict all tokens after the first, including the final short window."""
    full_windows, remainder = divmod(len(ids) - 1, context_len)
    for offset in range(0, full_windows, batch_size):
        starts = range(offset * context_len, min(full_windows, offset + batch_size) * context_len, context_len)
        x = np.stack([ids[start:start + context_len] for start in starts])
        y = np.stack([ids[start + 1:start + context_len + 1] for start in starts])
        yield (torch.tensor(x, dtype=torch.long, device=device), torch.tensor(y, dtype=torch.long, device=device))
    if remainder:
        start = full_windows * context_len
        yield (torch.tensor(np.array(ids[start:-1]), dtype=torch.long, device=device).unsqueeze(0),
               torch.tensor(np.array(ids[start + 1:]), dtype=torch.long, device=device).unsqueeze(0))


def full_training_steps(token_count, context_len, batch_size, accumulation, epochs):
    windows, remainder = divmod(token_count - 1, context_len)
    microbatches = math.ceil(windows / batch_size) + bool(remainder)
    return math.ceil(microbatches / accumulation) * epochs


def select_precision(requested, device):
    if requested not in ('auto', 'fp32', 'bf16'):
        raise ValueError('training.precision must be auto, fp32, or bf16')
    if requested == 'fp32':
        return 'fp32'
    supported = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    if requested == 'bf16' and not supported:
        raise ValueError('BF16 requires a supported CUDA GPU; use --precision fp32 on this device')
    return 'bf16' if supported else 'fp32'


def accumulation_groups(batches, steps):
    """Bounded groups of input tensors; activations are computed one microbatch at a time."""
    iterator = iter(batches)
    while group := list(islice(iterator, steps)):
        yield group


def train_update(model, optimizer, microbatches, device, precision):
    """One token-weighted optimizer update, including a final incomplete group."""
    model.train()
    optimizer.zero_grad()
    tokens = sum(y.numel() for _, y in microbatches)
    total_loss = torch.zeros((), device=device)
    for x, y in microbatches:
        context = torch.autocast(device_type='cuda', dtype=torch.bfloat16) if precision == 'bf16' else nullcontext()
        # KEEP DEFAULT: autocast and F.cross_entropy below already use PyTorch.
        # NEW EXPERIMENT: objective = LM loss + 0.01 * balancing + 0.001 * z-loss;
        # requires a model output carrying raw router logits/statistics first.
        with context:
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                   reduction='sum') / tokens
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss; last periodic checkpoint is preserved')
        loss.backward()
        total_loss += loss.detach()
    # Custom AdamW clips the accumulated gradient once, then advances its LR.
    # STANDARD REPLACEMENT: with torch.optim.AdamW, clip global accumulated gradients
    # here before step(), then advance the external scheduler once per update.
    optimizer.step()
    return total_loss.item(), tokens


def save_checkpoint(path, model, optimizer, config, step, epoch, tokens_seen, val_bpb):
    architecture = {k: v for k, v in config['model'].items() if k not in ('context_len', 'dropout')}
    checkpoint = {
        'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'architecture': architecture, 'context_len': config['model']['context_len'],
        'dropout': config['model']['dropout'], 'step': step, 'epoch': epoch,
        'tokens_seen': tokens_seen, 'validation_bpb': None if val_bpb is None else float(val_bpb),
        'tokenizer_sha256': hashlib.sha256(config['paths']['tokenizer'].read_bytes()).hexdigest(),
        'dataset': config['pretraining']['dataset'], 'revision': config['pretraining']['revision'],
        'seed': config['pretraining']['seed'],
        'precision': config['training']['precision'],
        'gradient_accumulation_steps': config['training']['gradient_accumulation_steps'],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    print(f'Checkpoint saved: {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--max-steps', type=int, help='Override the configured training step limit')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'])
    parser.add_argument('--precision', choices=['auto', 'fp32', 'bf16'])
    parser.add_argument('--prepare-only', action='store_true', help='Fit/load the tokenizer without training')
    args = parser.parse_args()
    config = load_config(args.config)
    settings = config['pretraining']
    accumulation = config['training'].setdefault('gradient_accumulation_steps', 1)
    if type(accumulation) is not int or accumulation <= 0:
        parser.error('training.gradient_accumulation_steps must be a positive integer')
    if args.max_steps is not None:
        settings['max_steps'] = args.max_steps
        settings.pop('full_dataset', None)
    if settings['max_steps'] is not None and (type(settings['max_steps']) is not int or settings['max_steps'] <= 0):
        parser.error('pretraining.max_steps must be null (full dataset) or a positive integer')
    for key in ('save_interval', 'eval_interval', 'validation_stories',
                'tokenizer_train_stories', 'shuffle_buffer', 'threads'):
        if type(settings[key]) is not int or settings[key] <= 0:
            parser.error(f'pretraining.{key} must be a positive integer')
    for split in ('train', 'validation'):
        if settings.get(f'{split}_file'):
            settings[f'{split}_file'] = str(args.config.resolve().parent / settings[f'{split}_file'])
    torch.set_num_threads(settings['threads'])
    random.seed(settings['seed'])
    np.random.seed(settings['seed'])
    torch.manual_seed(settings['seed'])
    tokenizer = get_tokenizer(config)
    print(f'Tokenizer: {config["paths"]["tokenizer"]}', flush=True)
    ids = None
    if settings['max_steps'] is None or settings.get('full_dataset', False):
        ids = prepare_full_training(config, tokenizer)
        settings['max_steps'] = full_training_steps(len(ids), config['model']['context_len'],
            config['training']['batch_size'], accumulation, config['training']['epochs'])
        settings['full_dataset'] = True
        print(f'Full-dataset schedule: {settings["max_steps"]:,} optimizer updates; '
              f'{(len(ids)-1)*config["training"]["epochs"]:,} target token presentations', flush=True)
    if args.prepare_only:
        return
    device = get_device(args.device or config['device'])
    precision = select_precision(args.precision or config['training'].get('precision', 'auto'), device)
    config['training']['precision'] = precision
    checkpoint_path = config['paths']['checkpoint']
    if checkpoint_path.exists():
        parser.error('Checkpoint already exists; choose a new paths.checkpoint to start a new run')
    # Freeze a portable configuration beside the checkpoint for inference and CPT.
    exported = json.loads(args.config.read_text())
    exported['pretraining'].update(settings)
    exported['training'].update(config['training'])
    exported['device'] = args.device or config['device']
    import os
    for key, value in config['paths'].items():
        if key not in ('tokenizer', 'token_dir'):
            exported['paths'][key] = os.path.relpath(value, checkpoint_path.parent)
    exported['tokenizer']['output_dir'] = os.path.relpath(config['paths']['token_dir'], checkpoint_path.parent)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    (checkpoint_path.parent / 'config.json').write_text(json.dumps(exported, indent=2))
    with experiment(exported, checkpoint_path.parent) as tracker:
        torch.manual_seed(settings['seed'])
        model = build_model(config, device)
        options = dict(config['optimizer'])
        options['total_steps'] = settings['max_steps']
        optimizer = AdamW(model.parameters(), **options)
        validation = []
        for text in islice(stories(config, 'validation'), settings['validation_stories']):
            validation.extend(encode(pre_tokenizer(clean_text(text) + settings['separator']), tokenizer['merges']))
        if not validation:
            raise ValueError('Validation split is empty')
        validation = np.asarray(validation, dtype=np.uint16)
        step, tokens_seen, best = 0, 0, float('inf')
        val_bpb = None
        last_eval_step = -1
        history = checkpoint_path.parent / 'metrics.jsonl'
        effective_tokens = config['training']['batch_size'] * config['model']['context_len'] * accumulation
        print(f'Training on {device} ({precision}); max optimizer updates: {settings["max_steps"]}; '
              f'effective batch: {effective_tokens:,} tokens ({accumulation} microbatches)', flush=True)
        for epoch in range(config['training']['epochs']):
            if ids is not None:
                batches = cached_batches(ids, config['model']['context_len'], config['training']['batch_size'], device)
            else:
                batches = training_batches(stories(config, 'train'), tokenizer, config['model']['context_len'],
                    config['training']['batch_size'], settings['separator'], device)
            for microbatches in accumulation_groups(batches, accumulation):
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                started = time.perf_counter()
                loss, update_tokens = train_update(model, optimizer, microbatches, device, precision)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                step += 1
                tokens_seen += update_tokens
                if step % config['training']['log_interval'] == 0 or step == 1:
                    print(f'Epoch {epoch+1} step {step}: loss={loss:.4f}, lr={optimizer.alpha:.3g}', flush=True)
                    log_metrics(tracker, history, step, tokens_seen, train_loss=loss,
                                learning_rate=optimizer.alpha, train_tokens_per_second=update_tokens / elapsed,
                                gpu_memory_mb=torch.cuda.memory_allocated() / 2**20 if device.type == 'cuda' else 0.)
                final = step >= settings['max_steps']
                if step % settings['eval_interval'] == 0 or final:
                    val_bpb = evaluate(model, validation, tokenizer['vocab'], config['model']['context_len'],
                        config['training']['batch_size'], device)['bpb']
                    log_metrics(tracker, history, step, tokens_seen, validation_bpb=float(val_bpb),
                                learning_rate=optimizer.alpha)
                    last_eval_step = step
                    print(f'Validation BPB: {val_bpb:.4f}', flush=True)
                    if val_bpb < best:
                        best = val_bpb
                        save_checkpoint(checkpoint_path.with_name('best.pt'), model, optimizer, config,
                                        step, epoch+1, tokens_seen, val_bpb)
                if step % settings['save_interval'] == 0 or final:
                    save_checkpoint(checkpoint_path, model, optimizer, config, step, epoch+1, tokens_seen, val_bpb)
                    save_checkpoint(checkpoint_path.with_name(f'step_{step:08d}.pt'), model, optimizer,
                                    config, step, epoch+1, tokens_seen, val_bpb)
                if final:
                    break
            if step >= settings['max_steps']:
                break
        if step == 0:
            raise ValueError('Training split is too short for one context window')
        # A finite dataset may end before max_steps. Evaluate and save those final weights too.
        if last_eval_step != step:
            val_bpb = evaluate(model, validation, tokenizer['vocab'], config['model']['context_len'],
                config['training']['batch_size'], device)['bpb']
            log_metrics(tracker, history, step, tokens_seen, validation_bpb=float(val_bpb),
                        learning_rate=optimizer.alpha)
        save_checkpoint(checkpoint_path, model, optimizer, config, step, epoch+1, tokens_seen, val_bpb)
        if val_bpb < best:
            save_checkpoint(checkpoint_path.with_name('best.pt'), model, optimizer, config,
                            step, epoch+1, tokens_seen, val_bpb)
        print(f'Saved CPT-ready checkpoint: {checkpoint_path}', flush=True)


if __name__ == '__main__':
    main()
