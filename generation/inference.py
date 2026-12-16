"""Generate continuations from the checkpoint saved by the training scripts."""

import argparse
from pathlib import Path
import pickle

import torch

from config import DEFAULT_CONFIG, load_config, get_device, build_model, load_weights
# STANDARD REPLACEMENT: new HF-tokenizer checkpoints need a matching tokenizer
# adapter here. Keep legacy BPE support for existing TinyStories/Sopranos weights.
from tokenizer.tokenizer import decode, encode, pre_tokenizer



@torch.inference_mode()
def generate(model, tokens, max_new_tokens=100, temperature=0.8, top_k=50, stop_token_ids=None):
    """Return prompt and sampled tokens, using a sliding context window."""
    model.eval()
    context_len = model.embedding.pos_embed.num_embeddings
    for _ in range(max_new_tokens):
        logits = model(tokens[:, -context_len:])[:, -1, :]
        if temperature == 0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k:
                values, indices = torch.topk(logits, min(top_k, logits.size(-1)))
                choice = torch.multinomial(torch.softmax(values, dim=-1), 1)
                next_token = indices.gather(-1, choice)
            else:
                next_token = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        tokens = torch.cat((tokens, next_token), dim=1)
        if stop_token_ids and tokens.shape[1] >= len(stop_token_ids):
            suffix = torch.tensor(stop_token_ids, device=tokens.device)
            if torch.all(tokens[:, -len(stop_token_ids):] == suffix):
                break
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Text to continue; omitted prompts are read interactively",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument(
        "--temperature", type=float, help="0 selects the most likely token"
    )
    parser.add_argument(
        "--top-k", type=int, help="0 samples from the entire vocabulary"
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stop-text", help="End generation at this text delimiter")
    args = parser.parse_args()
    config = load_config(args.config)
    for key in ("max_new_tokens", "temperature", "top_k"):
        if getattr(args, key) is None:
            setattr(args, key, config["inference"][key])
    args.checkpoint = args.checkpoint or config["paths"]["checkpoint"]
    args.tokenizer = args.tokenizer or config["paths"]["tokenizer"]
    if args.max_new_tokens < 0 or args.temperature < 0 or args.top_k < 0:
        parser.error("token count, temperature, and top-k must be nonnegative")
    prompt = args.prompt if args.prompt is not None else input("Prompt: ")
    if not prompt:
        parser.error("provide a nonempty prompt")
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = get_device(args.device or config["device"])
    model = build_model(config, device)
    load_weights(model, args.checkpoint, device, tokenizer_path=args.tokenizer)
    vocab_size = config["model"]["vocab_size"]
    with args.tokenizer.open("rb") as file:
        tokenizer = pickle.load(file)
    if set(tokenizer["vocab"]) != set(range(vocab_size)):
        parser.error("tokenizer vocabulary does not match checkpoint")
    tokens = torch.tensor(
        [encode(pre_tokenizer(prompt), tokenizer["merges"])],
        dtype=torch.long,
        device=device,
    )
    stop_text = args.stop_text or config["inference"].get("stop_text")
    stop_ids = encode(pre_tokenizer(stop_text), tokenizer["merges"]) if stop_text else None
    output = generate(model, tokens, args.max_new_tokens, args.temperature, args.top_k, stop_ids)
    continuation = decode(output[0, tokens.shape[1]:].tolist(), tokenizer["vocab"])
    if stop_text:
        continuation = continuation.split(stop_text, 1)[0]
    print(prompt + continuation)


if __name__ == "__main__":
    main()
