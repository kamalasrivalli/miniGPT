import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.W_Q = nn.Linear(embedding_dim, embedding_dim)
        self.W_K = nn.Linear(embedding_dim, embedding_dim)
        self.W_V = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)

        d_k = Q.size(-1)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / (d_k ** 0.5)

        seq_len = x.size(1)

        mask = torch.tril(
            torch.ones(seq_len, seq_len, device=x.device)
        )

        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)

        output = weights @ V

        return output


if __name__ == "__main__":
    batch_size = 2
    seq_len = 10
    embedding_dim = 64

    x = torch.randn(batch_size, seq_len, embedding_dim)

    attention = SelfAttention(embedding_dim)

    output = attention(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)