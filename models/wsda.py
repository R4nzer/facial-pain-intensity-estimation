"""Weakly Supervised Domain Adaptation wrapper for I3D."""

import torch
import torch.nn as nn
from torch.autograd import Function

from .i3d import Unit3D


class ReverseLayerF(Function):
    """Gradient Reversal Layer for domain adaptation."""
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class I3D_WSDDA(nn.Module):
    """I3D with domain adaptation classification head."""
    def __init__(self, model, num_classes=6):
        super().__init__()
        self.backbone = model
        self.target_predictions = nn.Sequential(
            Unit3D(1024, 512, [1, 1, 1], activation_fn=None,
                   use_batch_norm=False, use_bias=True),
            Unit3D(512, num_classes, [1, 1, 1], activation_fn=None,
                   use_batch_norm=False, use_bias=True),
        )
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, alpha=0, flag=0, neutralframes=None, subids=None, domain=None):
        feature = self.backbone.extract_features(x)
        new_feature = self.dropout(feature)
        class_output = self.target_predictions(new_feature)
        return feature, class_output
