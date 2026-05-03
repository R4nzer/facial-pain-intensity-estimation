"""Differentiable soft argmax for ordinal regression."""

import torch
import torch.nn as nn


class SoftArgmax1D(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.num_classes = num_classes
        self.register_buffer('indices', torch.arange(num_classes, dtype=torch.float32))

    def forward(self, x):
        weights = torch.softmax(x, dim=-1)
        return torch.sum(weights * self.indices, dim=-1)
