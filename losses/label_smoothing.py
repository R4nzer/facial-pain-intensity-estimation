"""Label Smoothing Regularization with Gaussian soft labels and class weighting."""

import torch
import torch.nn as nn
import numpy as np


class LabelSmoothingLoss(nn.Module):
    def __init__(self, num_classes=6, smooth_factor=0.1, reduction='mean'):
        super().__init__()
        self.num_classes = num_classes
        self.e = smooth_factor
        self.reduction = reduction
        self._soft_targets = self._build_soft_targets()

    def _gaussian(self, mu):
        x = np.linspace(0, self.num_classes - 1, self.num_classes)
        gauss = np.exp(-np.power(x - mu, 2.) / (2 * 0.3 ** 2))
        return torch.from_numpy(gauss / gauss.sum()).float()

    def _build_soft_targets(self):
        targets = torch.stack([self._gaussian(i) for i in range(self.num_classes)])
        return targets

    def _class_weights(self, target):
        weights = torch.zeros(self.num_classes)
        values, counts = torch.unique(target, return_counts=True)
        weights[values.long()] = counts.float()
        weights = target.size(0) / (weights + 1e-6)
        return weights[target.long()]

    def forward(self, x, target):
        soft_target = self._soft_targets.to(x.device)
        smoothed = soft_target[target.long()]
        sample_weights = self._class_weights(target).to(x.device)
        log_x = torch.log(x + 1e-8)
        loss = torch.sum(-log_x * smoothed, dim=1)
        loss = loss * sample_weights
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss
