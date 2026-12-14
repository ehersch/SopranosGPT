"""Frozen text splits, independently trained BPEs, and exact byte accounting."""
import hashlib
import json
import pickle

import numpy as np
import torch
import torch.nn.functional as F

from tokenizer.tokenizer import clean_text, decode, encode, pre_tokenizer, train


def prepare(config, output):
    texts = {split: clean_text((config['data_dir'] / f'{split}.txt').read_text(encoding='utf-8'))
             for split in ('train', 'val', 'test')}
    if not all(texts.values()):
        raise ValueError('All three text splits must be nonempty')
    manifest = {split: {'sha256': hashlib.sha256(text.encode()).hexdigest(),
                        'bytes': len(text.encode())} for split, text in texts.items()}
    source_manifest = {split: hashlib.sha256((config['data_dir'] / f'{split}.txt').read_bytes()).hexdigest()
                       for split in texts}
    source_path = output / 'source_files.json'
    if source_path.exists() and json.loads(source_path.read_text()) != source_manifest:
        raise ValueError('Raw text files changed; use a new study output directory')
    source_path.write_text(json.dumps(source_manifest, indent=2))
    path = output / 'splits.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Text splits changed; use a new study output directory')
    path.write_text(json.dumps(manifest, indent=2))
    for size in sorted({run['vocab_size'] for run in config['runs'].values()}):
        directory = output / 'tokenizers' / str(size)
        if (directory / 'stats.json').exists():
            continue
        directory.mkdir(parents=True, exist_ok=True)
        vocab, merges = train(pre_tokenizer(texts['train']), size)
        if len(vocab) != size:
            raise ValueError(f'Insufficient training text for vocabulary {size}')
        with (directory / 'tokenizer.pkl').open('wb') as file:
            pickle.dump({'vocab': vocab, 'merges': merges}, file)
        stats = {}
        for split, text in texts.items():
            ids = encode(pre_tokenizer(text), merges)
            assert decode(ids, vocab) == text
            np.asarray(ids, dtype=np.uint16).tofile(directory / f'{split}.bin')
            stats[split] = {'tokens': len(ids), 'bytes': len(text.encode()),
                            'bytes_per_token': len(text.encode()) / len(ids)}
        (directory / 'stats.json').write_text(json.dumps(stats, indent=2))
    return texts


def windows(ids, starts, length, device):
    # A fixed newline conditions the first token. Every target, including the
    # first and final tokens, is scored once in evaluation. No tokenizer BOS.
    x, y = [], []
    for start in starts:
        targets = ids[start:start + length]
        previous = 10 if start == 0 else int(ids[start - 1])
        y.append(targets)
        x.append(np.concatenate(([previous], targets[:-1])))
    return (torch.as_tensor(np.stack(x), dtype=torch.long, device=device),
            torch.as_tensor(np.stack(y), dtype=torch.long, device=device))


@torch.inference_mode()
def evaluate(model, ids, vocab, context_len, batch_size, device):
    model.eval()
    nll, byte_count, targets_count = 0., 0, 0
    full_end = len(ids) // context_len * context_len
    for offset in range(0, full_end, context_len * batch_size):
        starts = range(offset, min(full_end, offset + context_len * batch_size), context_len)
        x, y = windows(ids, starts, context_len, device)
        logits = model(x)
        nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='sum').item()
        targets_count += y.numel()
    if full_end < len(ids):
        x, y = windows(ids, [full_end], len(ids) - full_end, device)
        logits = model(x)
        nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='sum').item()
        targets_count += y.numel()
    byte_count = sum(len(vocab[int(token)]) for token in ids)
    assert targets_count == len(ids)
    return {'bpb': nll / (np.log(2) * byte_count), 'bytes': byte_count, 'tokens': targets_count}
