from dataclasses import dataclass


@dataclass
class GPTConfig:
    # Tokenizer
    vocab_size: int = 32000

    # Model
    hidden_size: int = 512
    num_layers: int = 12
    num_heads: int = 8

    # Context
    max_seq_len: int = 1024

    # Feed-forward network
    intermediate_size: int = 1376

    # Dropout
    dropout: float = 0.0

    # RoPE
    rope_theta: float = 10000.0

    # Special tokens
    bos_token_id: int = 1
    eos_token_id: int = 2