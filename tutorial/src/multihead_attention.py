import torch
import torch.nn as nn
import torch.nn.functional as F
from RoPe import apply_rope


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.W_Q = nn.Linear(embedding_dim, embedding_dim)
        self.W_K = nn.Linear(embedding_dim, embedding_dim)
        self.W_V = nn.Linear(embedding_dim, embedding_dim)

        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def forward(self, x, cache=None):

        batch_size, seq_len, embedding_dim = x.shape

        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)

        Q = Q.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        K = K.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        V = V.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        Q, K = apply_rope(Q, K)

        if cache is not None:
            K, V = cache.update(K, V)

        scores = Q @ K.transpose(-2, -1)

        scores = scores / (self.head_dim ** 0.5)

        mask = torch.tril(
            torch.ones(
                seq_len,
                seq_len,
                device=x.device
            )
        )

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        attention = weights @ V

        attention = attention.transpose(1, 2)

        attention = attention.contiguous().view(
            batch_size,
            seq_len,
            embedding_dim
        )

        return self.output_projection(attention)


if __name__ == "__main__":

    x = torch.randn(2, 10, 64)

    attention = MultiHeadAttention(
        embedding_dim=64,
        num_heads=4
    )

    output = attention(x)

    print("Input:", x.shape)
    print("Output:", output.shape)