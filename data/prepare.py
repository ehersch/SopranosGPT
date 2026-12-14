import re
import random
import unicodedata
from pathlib import Path

random.seed(42)

DATA_DIR = Path("data")
EOS = "<|endoftext|>"


def clean(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n")
    text = text.replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


files = sorted((DATA_DIR / "raw").glob("*.txt"))
random.shuffle(files)

n = len(files)
train_end = int(n * 0.8)
val_end = int(n * 0.9)

# shuffle the episodes, but keep the text within the episode unshuffled
splits = {
    "train": files[:train_end],
    "val": files[train_end:val_end],
    "test": files[val_end:],
}

for name, episodes in splits.items():
    documents = [clean(path.read_text(encoding="utf-8")) for path in episodes]

    corpus = f"\n{EOS}\n".join(documents) + f"\n{EOS}"

    (DATA_DIR / f"{name}.txt").write_text(corpus, encoding="utf-8")

    print(f"{name}: {len(episodes)} episodes, " f"{len(corpus.split()):,} words")
