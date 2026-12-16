from loss.cross_entropy_loss import CrossEntropyLoss
# STANDARD REPLACEMENT: migrate this legacy CPT batcher to torch DataLoader,
# keeping next-token shifting and the exact pretrained tokenizer unchanged.
from model.dataloader import DataLoader
from optim.adamw import AdamW
import numpy as np
import torch
import pickle
import json
from study.data import evaluate

from config import DEFAULT_CONFIG, load_config, get_device, build_model, load_weights
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--init-from", help="Initialize CPT from a pretrained checkpoint")
    args = parser.parse_args()
    config = load_config(args.config)
    device = get_device(config["device"])
    print("Training device:", device)
    data = np.memmap(config["paths"]["token_dir"] / "train.bin", dtype=np.uint16, mode="r")
    dataloader = DataLoader(data, context_len=config["model"]["context_len"],
                            batch_size=config["training"]["batch_size"], device=device)
    model = build_model(config, device)
    init_from = args.init_from or config["paths"].get("pretrained_checkpoint")
    if init_from:
        load_weights(model, init_from, device, tokenizer_path=config["paths"]["tokenizer"])
    options = dict(config["optimizer"])
    options.setdefault("total_steps", len(dataloader) * config["training"]["epochs"])
    optimizer = AdamW(model.parameters(), **options)
    cross_entropy_loss = CrossEntropyLoss()

    checkpoint = config["paths"]["checkpoint"]
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    stopping = config["training"].get("early_stopping")
    best, bad_epochs = float("inf"), 0
    if stopping:
        if type(stopping["patience"]) is not int or stopping["patience"] <= 0 or stopping.get("min_delta", 0) < 0:
            parser.error("early_stopping requires positive integer patience and nonnegative min_delta")
        validation = np.memmap(config["paths"]["token_dir"] / "val.bin", dtype=np.uint16, mode="r")
        with config["paths"]["tokenizer"].open("rb") as file:
            vocab = pickle.load(file)["vocab"]

    for epoch in range(config["training"]["epochs"]):
        model.train()
        for step, (X, Y) in enumerate(dataloader):
            optimizer.zero_grad()
            logits = model(X)
            loss = cross_entropy_loss(logits, Y)
            loss.backward()
            optimizer.step()

            if step % config["training"]["log_interval"] == 0 or step == len(dataloader) - 1:
                print(
                    f"Epoch {epoch + 1}, step {step + 1}/{len(dataloader)}: loss={loss.item():.4f}"
                )

        if stopping:
            bpb = evaluate(model, validation, vocab, config["model"]["context_len"],
                           config["training"]["batch_size"], device)["bpb"]
            print(f"Validation BPB: {bpb:.4f}")
            with checkpoint.with_suffix(".metrics.jsonl").open("a") as file:
                file.write(json.dumps({"epoch": epoch + 1, "validation_bpb": bpb}) + "\n")
            if bpb < best - stopping.get("min_delta", 0):
                best, bad_epochs = bpb, 0
                torch.save(model.state_dict(), checkpoint.with_name("best.pt"))
            else:
                bad_epochs += 1
                if bad_epochs >= stopping["patience"]:
                    print(f"Early stopping after epoch {epoch + 1}")
                    break

    config["paths"]["checkpoint"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), config["paths"]["checkpoint"])


if __name__ == "__main__":
    main()
