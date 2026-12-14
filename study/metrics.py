"""Parameter accounting and a common dense-matmul FLOP estimate."""


def parameter_counts(model):
    token = model.embedding.embedding_layer.weight.numel()
    position = model.embedding.pos_embed.weight.numel()
    backbone = sum(p.numel() for p in model.layers.parameters()) + sum(p.numel() for p in model.final_norm.parameters())
    bias = model.lm_head.bias.numel()
    total = sum(p.numel() for p in model.parameters())
    assert model.lm_head.weight is model.embedding.embedding_layer.weight
    assert total == token + position + backbone + bias
    return dict(total=total, token_embeddings=token, positional_embeddings=position,
                backbone=backbone, output_bias=bias)


def training_flops(run, length, batch_size):
    # Forward: 2 FLOPs/multiply-add. Backprop ~2x forward => 6 total.
    # Q/K/V/out + two MLP matrices + QK/AV attention + vocabulary output.
    d, m, layers, vocab = (run[k] for k in ('d', 'mlp_dim', 'num_layers', 'vocab_size'))
    return 6 * batch_size * (layers * (4 * length * d*d + 2 * length * d*m + 2 * length*length * d)
                             + length * d * vocab)
