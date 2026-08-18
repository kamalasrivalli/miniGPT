import torch
import torch.nn.functional as F

from gpt import MiniGPT


# Small example vocabulary
vocab_size = 500
batch_size = 2
seq_len = 10

model = MiniGPT(
    vocab_size=vocab_size
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4
)


# Fake token IDs for now
x = torch.randint(
    0,
    vocab_size,
    (batch_size, seq_len)
)

# Target is the next token
y = torch.roll(x, shifts=-1, dims=1)


logits = model(x)

loss = F.cross_entropy(
    logits.reshape(-1, vocab_size),
    y.reshape(-1)
)

optimizer.zero_grad()

loss.backward()

optimizer.step()

print("Loss:", loss.item())