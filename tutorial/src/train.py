import torch
import torch.nn.functional as F

from gpt import MiniGPT
from tokenizer import BPETokenizer


# Load text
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


# Model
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


# Training
steps = 1000

for step in range(steps):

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

    logits = model(x)

    loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        y.reshape(-1)
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step}: loss = {loss.item():.4f}")


# Save
torch.save(model.state_dict(), "mini_gpt.pth")

tokenizer.save("tokenizer.json")

print("Model and tokenizer saved.")