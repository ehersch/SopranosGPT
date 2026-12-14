# Transformer implementation

The active TinyStories model has **10,654,976 parameters**, vocabulary 4096,
12 blocks, hidden dimension 256, 8 attention heads (32 dimensions each),
MLP dimension 1024, and context length 512. It uses learned absolute positional
embeddings, causal self-attention, GELU MLPs, pre-RMSNorm, a final RMSNorm, and
input/output weight tying. Dropout is 0.1 in the current configuration.

See the [architecture and parameter breakdown](../README.md#current-model-architecture)
and [active configuration](../configs/tinystories.json).

## Normalization

Pre-norm keeps normalization out of the main residual stream. Only the input to the attention or MLP branch is normalized.

## Legacy small-model parameter count

The legacy configuration in `configs/default.json` has **448,704 trainable parameters** (about 0.45 million):
vocabulary size 2,048, context length 256, model dimension 64, six blocks, and four
attention heads. The feed-forward hidden dimension is 4 × 64 = 256.

Each linear layer includes a bias. Each RMSNorm has one learned scale per feature
and no bias.

| Component | Calculation | Parameters |
| --- | --- | ---: |
| Token embeddings | 2,048 × 64 | 131,072 |
| Position embeddings | 256 × 64 | 16,384 |
| Q, K, V and output projections, per block | 4 × (64 × 64 + 64) | 16,640 |
| Feed-forward network, per block | (64 × 256 + 256) + (256 × 64 + 64) | 33,088 |
| Two RMSNorms, per block | 2 × 64 | 128 |
| Six complete blocks | 6 × (16,640 + 33,088 + 128) | 299,136 |
| Final RMSNorm | 64 | 64 |
| Language modeling head: additional parameters | Bias only; weights tied to token embeddings | 2,048 |

Total: **131,072 + 16,384 + 299,136 + 64 + 2,048 = 448,704**.

Weight tying makes `lm_head.weight` and the token embedding weight the same
parameter, so their 131,072 values are counted only once. Splitting attention into
four heads does not add parameters: it reshapes the existing projected features.

The count was verified on an instance with this configuration using:

```python
sum(p.numel() for p in model.parameters() if p.requires_grad)
```
