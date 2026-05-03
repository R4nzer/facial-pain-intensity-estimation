"""Inception-v1 I3D architecture.

Reference:
    Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset
    Joao Carreira, Andrew Zisserman
    https://arxiv.org/abs/1705.07750
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaxPool3dSamePadding(nn.MaxPool3d):
    def compute_pad(self, dim, s):
        if s % self.stride[dim] == 0:
            return max(self.kernel_size[dim] - self.stride[dim], 0)
        else:
            return max(self.kernel_size[dim] - (s % self.stride[dim]), 0)

    def forward(self, x):
        (batch, channel, t, h, w) = x.size()
        pad_t = self.compute_pad(0, t)
        pad_h = self.compute_pad(1, h)
        pad_w = self.compute_pad(2, w)
        pad = (pad_w // 2, pad_w - pad_w // 2,
               pad_h // 2, pad_h - pad_h // 2,
               pad_t // 2, pad_t - pad_t // 2)
        x = F.pad(x, pad)
        return super().forward(x)


class Unit3D(nn.Module):
    def __init__(self, in_channels, output_channels, kernel_shape=(1, 1, 1),
                 stride=(1, 1, 1), padding=0, activation_fn=F.relu,
                 use_batch_norm=True, use_bias=False):
        super().__init__()
        self._output_channels = output_channels
        self._kernel_shape = kernel_shape
        self._stride = stride
        self._use_batch_norm = use_batch_norm
        self._activation_fn = activation_fn
        self._use_bias = use_bias
        self.padding = padding

        self.conv3d = nn.Conv3d(
            in_channels=in_channels, out_channels=output_channels,
            kernel_size=kernel_shape, stride=stride, padding=0, bias=use_bias
        )
        if use_batch_norm:
            self.bn = nn.BatchNorm3d(output_channels, eps=0.001, momentum=0.01)

    def compute_pad(self, dim, s):
        if s % self._stride[dim] == 0:
            return max(self._kernel_shape[dim] - self._stride[dim], 0)
        else:
            return max(self._kernel_shape[dim] - (s % self._stride[dim]), 0)

    def forward(self, x):
        (batch, channel, t, h, w) = x.size()
        pad_t = self.compute_pad(0, t)
        pad_h = self.compute_pad(1, h)
        pad_w = self.compute_pad(2, w)
        pad = (pad_w // 2, pad_w - pad_w // 2,
               pad_h // 2, pad_h - pad_h // 2,
               pad_t // 2, pad_t - pad_t // 2)
        x = F.pad(x, pad)
        x = self.conv3d(x)
        if self._use_batch_norm:
            x = self.bn(x)
        if self._activation_fn is not None:
            x = self._activation_fn(x)
        return x


class InceptionModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.b0 = Unit3D(in_channels, out_channels[0], kernel_shape=[1, 1, 1])
        self.b1a = Unit3D(in_channels, out_channels[1], kernel_shape=[1, 1, 1])
        self.b1b = Unit3D(out_channels[1], out_channels[2], kernel_shape=[3, 3, 3])
        self.b2a = Unit3D(in_channels, out_channels[3], kernel_shape=[1, 1, 1])
        self.b2b = Unit3D(out_channels[3], out_channels[4], kernel_shape=[3, 3, 3])
        self.b3a = MaxPool3dSamePadding(kernel_size=[3, 3, 3], stride=(1, 1, 1))
        self.b3b = Unit3D(in_channels, out_channels[5], kernel_shape=[1, 1, 1])

    def forward(self, x):
        b0 = self.b0(x)
        b1 = self.b1b(self.b1a(x))
        b2 = self.b2b(self.b2a(x))
        b3 = self.b3b(self.b3a(x))
        return torch.cat([b0, b1, b2, b3], dim=1)


class InceptionI3d(nn.Module):
    VALID_ENDPOINTS = (
        'Conv3d_1a_7x7', 'MaxPool3d_2a_3x3', 'Conv3d_2b_1x1', 'Conv3d_2c_3x3',
        'MaxPool3d_3a_3x3', 'Mixed_3b', 'Mixed_3c', 'MaxPool3d_4a_3x3',
        'Mixed_4b', 'Mixed_4c', 'Mixed_4d', 'Mixed_4e', 'Mixed_4f',
        'MaxPool3d_5a_2x2', 'Mixed_5b', 'Mixed_5c', 'Logits',
    )

    def __init__(self, num_classes=400, in_channels=3, dropout_keep_prob=0.5):
        super().__init__()
        self._num_classes = num_classes

        self.end_points = nn.ModuleDict()
        self.end_points['Conv3d_1a_7x7'] = Unit3D(in_channels, 64, [7, 7, 7], (2, 2, 2), (3, 3, 3))
        self.end_points['MaxPool3d_2a_3x3'] = MaxPool3dSamePadding([1, 3, 3], (1, 2, 2))
        self.end_points['Conv3d_2b_1x1'] = Unit3D(64, 64, [1, 1, 1])
        self.end_points['Conv3d_2c_3x3'] = Unit3D(64, 192, [3, 3, 3], padding=1)
        self.end_points['MaxPool3d_3a_3x3'] = MaxPool3dSamePadding([1, 3, 3], (1, 2, 2))
        self.end_points['Mixed_3b'] = InceptionModule(192, [64, 96, 128, 16, 32, 32])
        self.end_points['Mixed_3c'] = InceptionModule(256, [128, 128, 192, 32, 96, 64])
        self.end_points['MaxPool3d_4a_3x3'] = MaxPool3dSamePadding([3, 3, 3], (2, 2, 2))
        self.end_points['Mixed_4b'] = InceptionModule(480, [192, 96, 208, 16, 48, 64])
        self.end_points['Mixed_4c'] = InceptionModule(512, [160, 112, 224, 24, 64, 64])
        self.end_points['Mixed_4d'] = InceptionModule(512, [128, 128, 256, 24, 64, 64])
        self.end_points['Mixed_4e'] = InceptionModule(512, [112, 144, 288, 32, 64, 64])
        self.end_points['Mixed_4f'] = InceptionModule(528, [256, 160, 320, 32, 128, 128])
        self.end_points['MaxPool3d_5a_2x2'] = MaxPool3dSamePadding([2, 2, 2], (2, 2, 2))
        self.end_points['Mixed_5b'] = InceptionModule(832, [256, 160, 320, 32, 128, 128])
        self.end_points['Mixed_5c'] = InceptionModule(832, [384, 192, 384, 48, 128, 128])

        self.avg_pool = nn.AvgPool3d(kernel_size=[2, 7, 7], stride=(1, 1, 1))
        self.dropout = nn.Dropout(dropout_keep_prob)
        self.logits = Unit3D(1024, num_classes, [1, 1, 1],
                             activation_fn=None, use_batch_norm=False, use_bias=True)

    def replace_logits(self, num_classes):
        self._num_classes = num_classes
        self.logits = Unit3D(1024, num_classes, [1, 1, 1],
                             activation_fn=None, use_batch_norm=False, use_bias=True)

    def forward(self, x):
        for end_point in self.VALID_ENDPOINTS:
            if end_point in self.end_points:
                x = self.end_points[end_point](x)
        logits = self.logits(self.dropout(self.avg_pool(x)))
        return logits.squeeze(3).squeeze(3)

    def extract_features(self, x):
        for end_point in self.VALID_ENDPOINTS:
            if end_point in self.end_points:
                x = self.end_points[end_point](x)
        return self.avg_pool(x)
