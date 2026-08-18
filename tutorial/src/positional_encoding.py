import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    def __init__(self, max_seq_len, embedding_dim):
        super().__init__()

        self.position_embedding = nn.Embedding(
            max_seq_len,
            embedding_dim
        )

    def forward(self, token_embeddings):
        seq_len = token_embeddings.size(1)

        positions = torch.arange(
            seq_len,
            device=token_embeddings.device
        )

        return token_embeddings + self.position_embedding(positions)


if __name__ == "__main__":
    batch_size = 2
    seq_len = 10
    embedding_dim = 64

    token_embeddings = torch.randn(
        batch_size,
        seq_len,
        embedding_dim
    )

    positional = PositionalEmbedding(
        max_seq_len=128,
        embedding_dim=embedding_dim
    )

    output = positional(token_embeddings)

    print("Input shape:", token_embeddings.shape)
    print("Output shape:", output.shape)