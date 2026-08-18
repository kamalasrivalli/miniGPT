import torch
import torch.nn as nn

from embeddings import TokenEmbedding
from positional_encoding import PositionalEmbedding
from transformer_block import TransformerBlock
from kv_cache import KVCache
from LoRa import LoRALinear


class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=64,
        num_heads=4,
        num_layers=4,
        ff_dim=256,
        max_seq_len=128
    ):
        super().__init__()

        self.token_embedding = TokenEmbedding(
            vocab_size,
            embedding_dim
        )

        #self.position_embedding = PositionalEmbedding(
         #   max_seq_len,
          #  embedding_dim
        #)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim,
                num_heads,
                ff_dim
            )
            for _ in range(num_layers)
        ])

        self.caches = [
            KVCache()
            for _ in range(num_layers)
        ]

        self.output_layer = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, token_ids, use_cache=False):

        x = self.token_embedding(token_ids)
       

        for block, cache in zip(self.blocks, self.caches):

            if use_cache:
                x = block(x, cache=cache)
            else:
                x = block(x)

        logits = self.output_layer(x)

        return logits

    def clear_cache(self):
        for cache in self.caches:
            cache.clear()


if __name__ == "__main__":

    vocab_size = 500

    model = MiniGPT(
        vocab_size=vocab_size
    )

    token_ids = torch.randint(
        0,
        vocab_size,
        (2, 10)
    )

    logits = model(token_ids)


    print("Input:", token_ids.shape)
    print("Output:", logits.shape)