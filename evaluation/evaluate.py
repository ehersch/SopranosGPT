import torch
import math
import torch.nn.functional as F
import numpy as np
from model.dataloader import DataLoader

import argparse
from config import DEFAULT_CONFIG, load_config, get_device, build_model, load_weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    device = get_device(config["device"])
    model = build_model(config, device)
    load_weights(model, config["paths"]["checkpoint"], device)
    model.eval()
    data = np.memmap(config["paths"]["token_dir"] / "test.bin", dtype=np.uint16, mode="r")
    dataloader = DataLoader(data, context_len=config["model"]["context_len"],
                            batch_size=config["training"]["batch_size"], device=device)

    correct = 0
    total = 0
    total_loss = 0.0

    with torch.inference_mode():
        for X, Y in dataloader:
            logits = model(X)  # [batch, sequence, vocabulary]
            predictions = logits.argmax(dim=-1)
            correct += (predictions == Y).sum().item()
            total += Y.numel()
            total_loss += F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                Y.reshape(-1),
                reduction="sum",
            ).item()

    mean_loss = total_loss / total
    print(f"Test tokens evaluated: {total:,} (full context windows)")
    print(f"Next-token accuracy: {correct / total:.2%}")
    print(f"Test loss: {mean_loss:.4f}")
    print(f"Perplexity: {math.exp(mean_loss):.2f}")


if __name__ == "__main__":
    main()
