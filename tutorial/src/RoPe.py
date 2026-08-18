import torch


def apply_rope(q, k):
    # q, k: [batch, heads, seq_len, head_dim]

    seq_len = q.size(-2)
    head_dim = q.size(-1)

    position = torch.arange(
        seq_len,
        device=q.device
    )

    frequency = 1.0 / (
        10000 ** (
            torch.arange(
                0,
                head_dim,
                2,
                device=q.device
            ).float()
            / head_dim
        )
    )

    angles = position[:, None] * frequency[None, :]

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    q1 = q[..., 0::2]
    q2 = q[..., 1::2]

    k1 = k[..., 0::2]
    k2 = k[..., 1::2]

    q_rotated = torch.stack(
        [
            q1 * cos - q2 * sin,
            q1 * sin + q2 * cos
        ],
        dim=-1
    ).flatten(-2)

    k_rotated = torch.stack(
        [
            k1 * cos - k2 * sin,
            k1 * sin + k2 * cos
        ],
        dim=-1
    ).flatten(-2)

    return q_rotated, k_rotated