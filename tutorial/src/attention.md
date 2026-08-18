import torch
import torch.nn.functional as F


def self_attention(x):
    # x: [batch_size, seq_len, embedding_dim]

    Q = x
    K = x
    V = x

    d_k = Q.size(-1)

    scores = Q @ K.transpose(-2, -1)

    scores = scores / (d_k ** 0.5)

    weights = F.softmax(scores, dim=-1)

    output = weights @ V

    return output


if __name__ == "__main__":
    batch_size = 2
    seq_len = 10
    embedding_dim = 64

    x = torch.randn(
        batch_size,
        seq_len,
        embedding_dim
    )

    output = self_attention(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)