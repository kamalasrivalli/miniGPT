import torch

from gpt import MiniGPT
from tokenizer import BPETokenizer
from kv_cache import KVCache
from sampling import sample_next_token


with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = BPETokenizer(text, vocab_size=500)

vocab_size = max(
    tokenizer.encode(text)
) + 1

model = MiniGPT(
    vocab_size=vocab_size,
    max_seq_len=64
)

model.load_state_dict(
    torch.load("mini_gpt.pth")
)

model.eval()


prompt = "To be"

tokens = tokenizer.encode(prompt)

x = torch.tensor(
    [tokens],
    dtype=torch.long
)

model.clear_cache()

for _ in range(100):

    # Only send the newest token after the first pass
    if model.caches[0].key is None:
        x_input = x
    else:
        x_input = x[:, -1:]

    with torch.no_grad():
        logits = model(
            x_input,
            use_cache=True
        )

    logits = logits[:, -1, :]

    next_token = sample_next_token(
    logits,
    temperature=0.8,
    top_k=40,
    top_p=0.9
)

    x = torch.cat(
        [x, next_token],
        dim=1
    )

generated = tokenizer.decode(
    x[0].tolist()
)

print(generated)