import torch
import torch.nn as nn

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)


class Embed(nn.Module):
    def __init__(self, vocab_size=2048, embedding_dim=64, context_len=256, dropout=0.1):
        super().__init__()
        # KEEP DEFAULT: nn.Embedding is already a standard PyTorch component.
        self.embedding_layer = nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=embedding_dim
        )
        # NEW EXPERIMENT: the 84M proposal uses RoPE, not this learned-position table.
        # Apply rotary position transforms to attention Q/K and remove this table
        # AND its addition in forward together; a tokenizer change does not add RoPE.
        self.pos_embed = nn.Embedding(
            num_embeddings=context_len, embedding_dim=embedding_dim
        )
        self.dropout = nn.Dropout(dropout)

    # BPE vocab size is 2048
    def forward(self, data):
        B, T = data.shape

        # Generate T position indices on data.device
        positions = torch.arange(T, device=data.device)

        # Look up token embeddings
        token_embed = self.embedding_layer(data)

        # Look up positional embeddings
        pos_embed = self.pos_embed(positions)

        # Add and return
        return self.dropout(token_embed + pos_embed)


if __name__ == "__main__":
    model = Embed().to(device)

    data = torch.randint(0, 2048, (32, 256), device=device)
    out = model(data)

    print(out.shape)
    print(sum(p.numel() for p in model.parameters()))
