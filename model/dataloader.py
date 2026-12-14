import numpy as np
import torch

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)

def load(data, context_len, batch_size):
    starts = np.random.randint(0, len(data) - context_len, size=batch_size)

    X = np.stack([data[i : i + context_len] for i in starts])
    Y = np.stack([data[i + 1 : i + context_len + 1] for i in starts])

    return torch.tensor(X, dtype=torch.long).to(device), torch.tensor(
        Y, dtype=torch.long
    ).to(device)


# STANDARD REPLACEMENT: torch.utils.data.Dataset/IterableDataset + DataLoader.
# Return CPU tensors from workers; use pin_memory and transfer in the trainer.
# Token packing, exact target coverage, and domain metadata still need explicit code.
class DataLoader:
    def __init__(self, data, context_len, batch_size, device=device):
        if context_len <= 0 or batch_size <= 0:
            raise ValueError("context_len and batch_size must be positive")
        if len(data) <= context_len:
            raise ValueError("data must contain at least context_len + 1 tokens")
        self.data = data
        self.context_len = context_len
        self.batch_size = batch_size
        self.device = device

    def __len__(self):
        windows = (len(self.data) - 1) // self.context_len
        return (windows + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        # Visit every full window once; omit the incomplete trailing window.
        starts = np.arange(0, len(self.data) - self.context_len, self.context_len)
        np.random.shuffle(starts)
        for offset in range(0, len(starts), self.batch_size):
            batch = starts[offset : offset + self.batch_size]
            X = np.stack([self.data[i : i + self.context_len] for i in batch])
            Y = np.stack([self.data[i + 1 : i + self.context_len + 1] for i in batch])
            yield (
                torch.tensor(X, dtype=torch.long, device=self.device),
                torch.tensor(Y, dtype=torch.long, device=self.device),
            )
