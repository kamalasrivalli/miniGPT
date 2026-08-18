import torch

from gpt import MiniGPT
from LoRa import LoRALinear
from tokenizer import BPETokenizer

with open("data/german.txt", "r", encoding="utf-8") as f:
    german_text = f.read()

tokenizer = BPETokenizer.load("tokenizer.json")

tokens = tokenizer.encode(german_text)

print("Number of German tokens:", len(tokens))

model = MiniGPT(
    vocab_size=691,
    embedding_dim=64,
    num_heads=4,
    num_layers=4,
    max_seq_len=128
)

model.load_state_dict(
    torch.load("mini_gpt.pth")
)

model.eval()

for block in model.blocks:

    block.attention.W_Q = LoRALinear(
        block.attention.W_Q
    )

    block.attention.W_K = LoRALinear(
        block.attention.W_K
    )

    block.attention.W_V = LoRALinear(
        block.attention.W_V
    )

for name, param in model.named_parameters():

    if ".A" in name or ".B" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

total_params = sum(
    p.numel()
    for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)
print(
    "Trainable %:",
    100 * trainable_params / total_params
)

data = torch.tensor(
    tokens,
    dtype=torch.long
)

seq_len = 64

starts = torch.randint(
    0,
    len(data) - seq_len - 1,
    (32,)
)

x = torch.stack([
    data[i:i + seq_len]
    for i in starts
])

y = torch.stack([
    data[i + 1:i + seq_len + 1]
    for i in starts
])

print("Input shape:", x.shape)
print("Target shape:", y.shape)

optimizer = torch.optim.AdamW(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=1e-3
)

model.train()

for step in range(500):

    logits = model(x)

    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y.reshape(-1)
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if step % 50 == 0:
        print(
            f"Step {step}, Loss: {loss.item():.4f}"
        )

model.eval()

prompt = "Frage: Was ist die Hauptstadt von Deutschland?\nAntwort:"

prompt_tokens = tokenizer.encode(prompt)

x_test = torch.tensor(
    [prompt_tokens],
    dtype=torch.long
)

with torch.no_grad():
    logits = model(x_test)

next_token = torch.argmax(
    logits[:, -1, :],
    dim=-1
)

generated = prompt_tokens + [
    next_token.item()
]

print("Generated:")
print(tokenizer.decode(generated))