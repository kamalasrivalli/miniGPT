import torch
import torch.nn.functional as F

from gpt import MiniGPT
from tokenizer import BPETokenizer


# Load corpus
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Train tokenizer
tokenizer = BPETokenizer(text, vocab_size=500)

data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

vocab_size = max(data).item() + 1

print("Number of tokens:", len(data))
print("Vocabulary size:", vocab_size)


# Model settings
batch_size = 4
seq_len = 64

model = MiniGPT(
    vocab_size=vocab_size,
    max_seq_len=seq_len
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4
)


# Create one training batch
starts = torch.randint(
    0,
    len(data) - seq_len - 1,
    (batch_size,)
)

x = torch.stack([
    data[i:i + seq_len]
    for i in starts
])

y = torch.stack([
    data[i + 1:i + seq_len + 1]
    for i in starts
])


# Forward pass
logits = model(x)

loss = F.cross_entropy(
    logits.reshape(-1, vocab_size),
    y.reshape(-1)
)


# Update model
optimizer.zero_grad()
loss.backward()
optimizer.step()

print("Loss:", loss.item())