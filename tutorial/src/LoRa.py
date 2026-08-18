import torch
import torch.nn as nn


class LoRALinear(nn.Module):

    def __init__(
        self,
        linear,
        rank=8,
        alpha=16
    ):
        super().__init__()

        self.linear = linear

        # Freeze original weights
        for param in self.linear.parameters():
            param.requires_grad = False

        in_features = linear.in_features
        out_features = linear.out_features

        self.A = nn.Parameter(
            torch.randn(rank, in_features) * 0.01
        )

        self.B = nn.Parameter(
            torch.zeros(out_features, rank)
        )

        self.scaling = alpha / rank

    def forward(self, x):

        original = self.linear(x)

        update = x @ self.A.T
        update = update @ self.B.T

        return original + self.scaling * update