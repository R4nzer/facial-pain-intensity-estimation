"""VGG16 + LSTM for pain intensity estimation.

Combines VGG16 spatial feature extraction with LSTM temporal modeling.
Supports both single-image and sequence-based inference.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class VGG16LSTM(nn.Module):
    def __init__(self, input_size=512, hidden_size=7, num_classes=1):
        super().__init__()
        vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(vgg16.features.children())[:-1])
        self.pooling = nn.AdaptiveAvgPool2d((1, 1))
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        if x.dim() == 5:
            return self._forward_sequence(x)
        return self._forward_single(x)

    def _forward_single(self, x):
        out = self.features(x)
        out = self.pooling(out).squeeze(-1).squeeze(-1).unsqueeze(1)
        h0 = torch.zeros(1, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(1, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(out, (h0, c0))
        out = self.fc(out[:, -1, :])
        return self.sigmoid(out) * 5

    def _forward_sequence(self, x):
        batch_size, num_frames = x.size(0), x.size(1)
        h0 = torch.zeros(1, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(1, batch_size, self.hidden_size).to(x.device)
        features = []
        for i in range(num_frames):
            feat = self.features(x[:, i])
            feat = self.pooling(feat).squeeze(-1).squeeze(-1)
            features.append(feat)
        out = torch.stack(features, dim=1)
        out, _ = self.lstm(out, (h0, c0))
        out = self.fc(out)
        return torch.squeeze(self.sigmoid(out) * 5)
