import torch


def sample_next_token(
    logits,
    temperature=1.0,
    top_k=None,
    top_p=None
):
    # Temperature
    logits = logits / temperature

    # Top-k
    if top_k is not None:
        values, _ = torch.topk(logits, top_k)

        threshold = values[:, -1].unsqueeze(-1)

        logits = torch.where(
            logits < threshold,
            torch.full_like(logits, float("-inf")),
            logits
        )

    # Top-p
    if top_p is not None:
        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True
        )

        probabilities = torch.softmax(
            sorted_logits,
            dim=-1
        )

        cumulative_probs = torch.cumsum(
            probabilities,
            dim=-1
        )

        remove = cumulative_probs > top_p

        # Keep at least the most probable token
        remove[:, 0] = False

        sorted_logits[remove] = float("-inf")

        logits = torch.full_like(logits, float("-inf"))

        logits.scatter_(
            1,
            sorted_indices,
            sorted_logits
        )

    probabilities = torch.softmax(
        logits,
        dim=-1
    )

    return torch.multinomial(
        probabilities,
        num_samples=1
    )