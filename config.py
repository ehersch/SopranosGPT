"""Shared configuration, paths, device selection, and model construction."""
import json
from pathlib import Path

import torch

from model.model import SopranosGPT

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "default.json"


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    with path.open() as file:
        config = json.load(file)
    tokenizer = config["tokenizer"]
    size = tokenizer["vocab_size"]
    if type(size) is not int or not 256 <= size <= 65536:
        raise ValueError("tokenizer.vocab_size must be an integer between 256 and 65536")
    model = config["model"]
    if "vocab_size" in model and model["vocab_size"] != size:
        raise ValueError("model.vocab_size must match tokenizer.vocab_size; omit it to derive automatically")
    model["vocab_size"] = size
    for key in ("vocab_size", "context_len", "num_layers", "d", "num_heads"):
        if type(model[key]) is not int or model[key] <= 0:
            raise ValueError(f"model.{key} must be a positive integer")
    if "mlp_dim" in model and (type(model["mlp_dim"]) is not int or model["mlp_dim"] <= 0):
        raise ValueError("model.mlp_dim must be a positive integer")
    experts = model.get("num_experts", 1)
    active = model.get("active_experts", 1)
    if type(experts) is not int or experts < 1:
        raise ValueError("model.num_experts must be a positive integer")
    if type(active) is not int or not 1 <= active <= experts:
        raise ValueError("model.active_experts must be between 1 and model.num_experts")
    if experts > 1 and model.get("mlp_dim", 4 * model["d"]) % experts:
        raise ValueError("model.mlp_dim must be divisible by model.num_experts")
    if not 256 <= model["vocab_size"] <= 65536:
        raise ValueError("model.vocab_size must fit the byte tokenizer and uint16 data (256..65536)")
    if model["d"] % model["num_heads"]:
        raise ValueError("model.d must be divisible by model.num_heads")
    if not 0 <= model["dropout"] < 1:
        raise ValueError("model.dropout must be between 0 (inclusive) and 1")
    for key in ("epochs", "batch_size", "log_interval"):
        if type(config["training"][key]) is not int or config["training"][key] <= 0:
            raise ValueError(f"training.{key} must be a positive integer")
    for key, value in config["paths"].items():
        config["paths"][key] = path.parent / value
    output_dir = path.parent / tokenizer["output_dir"].format(vocab_size=size)
    config["paths"]["token_dir"] = output_dir
    config["paths"]["tokenizer"] = output_dir / "tokenizer.pkl"
    return config


def get_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if name not in ("cpu", "cuda", "mps"):
        raise ValueError("device must be auto, cpu, cuda, or mps")
    return torch.device(name)


# NEW EXPERIMENT: the 84M model also needs RoPE and explicit per-expert width;
# adding expert counts alone does not implement that architecture. Keep new
# schema/checkpoints separate from the running dense TinyStories experiment.
def build_model(config, device):
    # Position and attention windows share one context length.
    options = dict(config["model"])
    experts = options.pop("num_experts", 1)
    active = options.pop("active_experts", 1)
    model_class = SopranosGPT
    if experts > 1:
        from moe_model.model import SopranosGPT as MoESopranosGPT
        model_class = MoESopranosGPT
        options.update(num_experts=experts, active_experts=active)
    return model_class(**options, seq_len=options["context_len"]).to(device)


def load_weights(model, path, device, tokenizer_path=None):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if "architecture" in checkpoint and "model" in checkpoint:
            if tokenizer_path is not None and "tokenizer_sha256" in checkpoint:
                import hashlib
                if hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest() != checkpoint["tokenizer_sha256"]:
                    raise ValueError("Tokenizer differs from the pretrained checkpoint; reuse its exact tokenizer for CPT")
            heads = checkpoint["architecture"]["num_heads"]
            if heads != model.layers[0].attention.num_heads:
                raise ValueError("Attention head count differs from the study checkpoint")
            for key in ("num_experts", "active_experts"):
                if checkpoint["architecture"].get(key, 1) != getattr(model.layers[0], key, 1):
                    raise ValueError(f"{key} differs from the pretrained checkpoint")
            checkpoint = checkpoint["model"]
        # Legacy custom RMSNorm called its scale gamma; nn.RMSNorm calls it weight.
        # Only migrate keys belonging to actual RMSNorm modules in this model.
        checkpoint = dict(checkpoint)
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.RMSNorm):
                prefix = name + "." if name else ""
                old, new = prefix + "gamma", prefix + "weight"
                if old in checkpoint and new not in checkpoint:
                    checkpoint[new] = checkpoint.pop(old)
        model.load_state_dict(checkpoint)
    except RuntimeError as error:
        raise ValueError("Checkpoint does not match the active configuration; use the configuration used to train it.") from error
