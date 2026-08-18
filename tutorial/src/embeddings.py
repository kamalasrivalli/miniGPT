import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, token_ids):
        return self.embedding(token_ids)


if __name__ == "__main__":
    vocab_size = 500
    embedding_dim = 64

    embedding = TokenEmbedding(vocab_size, embedding_dim)

    token_ids = torch.tensor([10, 25, 100, 42])

    vectors = embedding(token_ids)

    print("Token IDs:", token_ids)
    print("Embedding shape:", vectors.shape)
    print(vectors)