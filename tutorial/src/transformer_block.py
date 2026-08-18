import torch
import torch.nn as nn

from multihead_attention import MultiHeadAttention


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, ff_dim):
        super().__init__()

        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads
        )

        self.norm1 = nn.LayerNorm(embedding_dim)

        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embedding_dim)
        )

        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x, cache=None):

        # Attention + residual
        x = x + self.attention(x, cache=cache)
        x = self.norm1(x)

        # Feed-forward + residual
        x = x + self.feed_forward(x)
        x = self.norm2(x)

        return x


if __name__ == "__main__":

    x = torch.randn(2, 10, 64)

    block = TransformerBlock(
        embedding_dim=64,
        num_heads=4,
        ff_dim=256
    )

    output = block(x)

    print("Input:", x.shape)
    print("Output:", output.shape)