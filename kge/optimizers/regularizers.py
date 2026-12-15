"""Cubic embedding penalty, following Lacroix et al. (2018)."""

from torch import nn


class N3(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, factors):
        if not self.weight:
            return 0.0
        return self.weight * sum(x.abs().pow(3).sum(-1).mean() for x in factors)
