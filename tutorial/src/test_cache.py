import torch

from multihead_attention import MultiHeadAttention
from kv_cache import KVCache


attention = MultiHeadAttention(
    embedding_dim=64,
    num_heads=4
)

cache = KVCache()


# First 3 tokens
x = torch.randn(1, 3, 64)

output = attention(
    x,
    cache=cache
)

print("First output:", output.shape)
print("Cached K:", cache.key.shape)
print("Cached V:", cache.value.shape)


# One new token
x = torch.randn(1, 1, 64)

output = attention(
    x,
    cache=cache
)

print("Second output:", output.shape)
print("Cached K:", cache.key.shape)
print("Cached V:", cache.value.shape)