import re
import unicodedata
import html
import numpy as np
from collections import Counter
from tqdm import tqdm
import pickle

# NEW EXPERIMENT: this dialogue cleaner collapses spaces/tabs and unescapes HTML.
# Do not reuse it blindly for code/math: preserve indentation and literal syntax
# under an explicit, versioned preprocessing policy for the five-domain corpus.
def clean_text(text):
    # Decode HTML entities
    text = html.unescape(text)

    # Normalize Unicode
    text = unicodedata.normalize("NFC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove invisible formatting characters
    text = re.sub(r"[\u200b\u2060\ufeff]", "", text)

    # Remove unwanted control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Normalize horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def pre_tokenizer(text):
    chunks = re.findall(r"\s+|\w+|[^\w\s]+", text)
    return chunks


def get_stats(chunks):
    counts = Counter()

    for ids in chunks:
        counts.update(zip(ids, ids[1:]))

    return counts


# pairs = get_stats(chunks)


def merge(ids, pair, new_id):
    result = []
    i = 0

    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1

    return result


# STANDARD REPLACEMENT: Hugging Face tokenizers BPE training (fast native backend),
# or train_new_from_iterator on an appropriate HF fast-tokenizer template. Fit
# one 16384-token vocabulary on balanced TRAINING samples from all five domains.
def train(chunks, vocab_size):
    """Fit weighted BPE, updating only chunks affected by each merge.

    Repeated pre-tokenized chunks are counted once with their frequency.
    Equal-frequency pairs use a deterministic lexicographic tie break.
    """
    import heapq
    if not 256 <= vocab_size <= 65536:
        raise ValueError("vocab_size must be between 256 and 65536")
    frequencies = Counter(chunks)
    sequences = [list(chunk.encode("utf-8")) for chunk in frequencies]
    weights = list(frequencies.values())
    counts = Counter()
    locations = {}
    for index, ids in enumerate(sequences):
        pairs = Counter(zip(ids, ids[1:]))
        for pair, count in pairs.items():
            counts[pair] += count * weights[index]
            locations.setdefault(pair, set()).add(index)
    heap = [(-count, pair) for pair, count in counts.items()]
    heapq.heapify(heap)
    vocab = {i: bytes([i]) for i in range(256)}
    merges = {}
    for new_id in tqdm(range(256, vocab_size)):
        while heap:
            negative_count, pair = heapq.heappop(heap)
            if counts[pair] > 0 and counts[pair] == -negative_count:
                break
        else:
            break
        affected = sorted(locations.get(pair, ()))
        changes = Counter()
        for index in affected:
            old = sequences[index]
            updated = merge(old, pair, new_id)
            before = Counter(zip(old, old[1:]))
            after = Counter(zip(updated, updated[1:]))
            for old_pair in before.keys() - after.keys():
                locations[old_pair].discard(index)
            for new_pair in after.keys() - before.keys():
                locations.setdefault(new_pair, set()).add(index)
            for changed in before.keys() | after.keys():
                changes[changed] += (after[changed] - before[changed]) * weights[index]
            sequences[index] = updated
        for changed, delta in changes.items():
            counts[changed] += delta
            if counts[changed] > 0:
                heapq.heappush(heap, (-counts[changed], changed))
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
    return vocab, merges


# STANDARD REPLACEMENT: saved HF fast tokenizer encode/encode_batch. Preserve
# special-token IDs and whitespace; changing the tokenizer invalidates old token
# caches and embedding semantics even if the vocabulary size is unchanged.
def encode(chunks, merges):
    # use to encode new text
    tokens = []
    for chunk in chunks:
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            pairs = zip(ids, ids[1:])
            pair = min(pairs, key=lambda p: merges.get(p, float("inf")))
            if pair not in merges:
                break

            ids = merge(ids, pair, merges[pair])

        tokens.extend(ids)
    return tokens


# STANDARD REPLACEMENT: the same saved HF tokenizer decode; persist tokenizer.json
# and configuration rather than expecting this legacy vocab/merges pickle format.
def decode(ids, vocab):
    result = bytearray()
    for id in ids:
        result.extend(vocab[id])
    return result.decode("utf-8", errors="replace")


def main():
    import argparse
    from config import DEFAULT_CONFIG, load_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--encode-only", action="store_true", help="Reuse the saved tokenizer to encode the text splits")
    parser.add_argument("--force", action="store_true", help="Replace existing tokenizer and token files")
    args = parser.parse_args()
    config = load_config(args.config)
    data_dir = config["paths"]["data_dir"]
    output_dir = config["paths"]["token_dir"]
    tokenizer_path = config["paths"]["tokenizer"]
    vocab_size = config["tokenizer"]["vocab_size"]
    outputs = [output_dir / f"{split}.bin" for split in ("train", "val", "test")]
    if not args.force and (any(path.exists() for path in outputs) or (not args.encode_only and tokenizer_path.exists())):
        parser.error("Outputs already exist; use a new output_dir or --force to replace them")
    # Read all splits before changing any saved artifacts. Fit BPE on training text only.
    texts = {split: clean_text((data_dir / f"{split}.txt").read_text(encoding="utf-8"))
             for split in ("train", "val", "test")}
    if args.encode_only:
        with tokenizer_path.open("rb") as file:
            saved = pickle.load(file)
        vocab, merges = saved["vocab"], saved["merges"]
    else:
        vocab, merges = train(pre_tokenizer(texts["train"]), vocab_size=vocab_size)
    if len(vocab) != vocab_size:
        parser.error(f"Tokenizer has {len(vocab)} tokens, requested {vocab_size}; use more training text or a smaller vocabulary")
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.encode_only:
        with tokenizer_path.open("wb") as file:
            pickle.dump({"vocab": vocab, "merges": merges}, file)
    print(f"Tokenizer and encoded splits: {output_dir}")

    for split in ["train", "val", "test"]:
        text = texts[split]

        split_chunks = pre_tokenizer(text)
        tokens = encode(split_chunks, merges)

        np.array(tokens, dtype=np.uint16).tofile(output_dir / f"{split}.bin")

        assert decode(tokens, vocab) == text

        num_bytes = len(text.encode("utf-8"))

        print(f"\n{split}:")
        print(f"Bytes: {num_bytes:,}")
        print(f"Tokens: {len(tokens):,}")
        print(f"Compression ratio: {num_bytes / max(len(tokens), 1):.2f}")
        print(f"Unique tokens: {len(set(tokens)):,}")
        print("Round-trip test passed!")


if __name__ == "__main__":
    main()
