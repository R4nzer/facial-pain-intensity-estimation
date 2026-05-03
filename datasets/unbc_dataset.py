"""UNBC-McMaster Shoulder Pain Expression Archive dataset loaders.

Provides two dataset modes:
- UNBCDataset: Single-frame loading with optional temporal downsampling
- UNBCSequenceDataset: Fixed-length sequence loading with sliding windows
"""

import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def list_data(sequence_root, label_root):
    """Scan UNBC directory tree and pair image/label paths."""
    train = {}
    for person_name in sorted(os.listdir(sequence_root)):
        person_path = os.path.join(sequence_root, person_name)
        if not os.path.isdir(person_path):
            continue
        train[person_name] = []
        for seq_name in sorted(os.listdir(person_path)):
            seq_path = os.path.join(person_path, seq_name)
            label_path = os.path.join(label_root, person_name, seq_name)
            if not os.path.isdir(seq_path) or not os.path.isdir(label_path):
                continue
            frames = sorted(os.listdir(seq_path), key=lambda x: int(x.split(".")[0][-3:]))
            labels = sorted(os.listdir(label_path), key=lambda x: int(x.split("_")[0][-3:]))
            entry_imgs = [os.path.join(seq_path, f) for f in frames]
            entry_labels = [os.path.join(label_path, l) for l in labels]
            train[person_name].append([entry_imgs, entry_labels])
    return train


def read_label(txt):
    """Read PSPI label and remap to 0-5 scale."""
    data = np.loadtxt(txt, dtype='float')
    if data <= 3:
        return int(data)
    elif data <= 5:
        return 4
    else:
        return 5


def downsample_images(class_people, sequence_root, label_root, interval=5):
    """Downsample frames: keep 1 frame if all labels in window are identical."""
    train = list_data(sequence_root, label_root)
    train_downsample = {}
    for subset in class_people:
        train_downsample[subset] = []
        for data in train.get(subset, []):
            images, label_paths = data[0], data[1]
            labels = [read_label(p) for p in label_paths]
            num_gap = len(images) // interval
            entry_imgs, entry_labels = [], []
            for k in range(num_gap):
                label_gap = labels[k * interval:k * interval + interval]
                if len(set(label_gap)) == 1:
                    entry_imgs.append(images[k * interval])
                    entry_labels.append(label_paths[k * interval])
                else:
                    for i in range(interval):
                        entry_imgs.append(images[k * interval + i])
                        entry_labels.append(label_paths[k * interval + i])
            train_downsample[subset].append([entry_imgs, entry_labels])
    return train_downsample


def list_sequences(class_people, sequence_root, label_root, num_frames=16, interval=5):
    """Create sliding-window sequences from downsampled frames."""
    train_images = downsample_images(class_people, sequence_root, label_root, interval)
    train_sequence = {}
    for subset in class_people:
        train_sequence[subset] = []
        for data in train_images.get(subset, []):
            images, labels = data[0], data[1]
            max_sequence = len(images) - (num_frames - 1)
            if max_sequence > 0:
                seqs, seq_labels = [], []
                for i in range(max_sequence):
                    seqs.append(images[i:i + num_frames])
                    seq_labels.append(labels[i:i + num_frames])
                train_sequence[subset].append([seqs, seq_labels])
    return train_sequence


def load_image(fname, crop_face=True, size=96):
    """Load and preprocess a single frame."""
    data = cv2.imread(fname)
    if crop_face:
        data = data[16:112, 0:96]
    data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    return transform(data)


def pcc(pred, true):
    """Compute Pearson Correlation Coefficient."""
    pred_mean = torch.mean(pred)
    true_mean = torch.mean(true)
    pred_diff = pred - pred_mean
    true_diff = true - true_mean
    product_sum = torch.sum(pred_diff * true_diff)
    sqrt_sum = torch.sqrt(torch.sum(pred_diff ** 2) * torch.sum(true_diff ** 2))
    return (product_sum / sqrt_sum).item() if sqrt_sum > 0 else 0.0


class UNBCDataset(Dataset):
    """Single-frame UNBC dataset for per-image pain estimation."""

    def __init__(self, image_root, label_root, subjects, image_size=96, crop_face=True):
        self.data = []
        train = list_data(image_root, label_root)
        for subject in subjects:
            for seq_data in train.get(subject, []):
                for img_path, lbl_path in zip(seq_data[0], seq_data[1]):
                    self.data.append((img_path, lbl_path, image_size, crop_face))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, lbl_path, size, crop = self.data[idx]
        image = load_image(img_path, crop_face=crop, size=size)
        label = read_label(lbl_path)
        return {'image': image, 'label': label}


class UNBCSequenceDataset(Dataset):
    """Sequence-based UNBC dataset for temporal pain estimation."""

    def __init__(self, image_root, label_root, subjects, num_frames=16,
                 interval=5, image_size=96, crop_face=True):
        self.data = []
        sequences = list_sequences(subjects, image_root, label_root,
                                   num_frames=num_frames, interval=interval)
        for subject in subjects:
            for seq_data in sequences.get(subject, []):
                for img_seq, lbl_seq in zip(seq_data[0], seq_data[1]):
                    self.data.append((img_seq, lbl_seq, image_size, crop_face))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_seq, lbl_seq, size, crop = self.data[idx]
        images = torch.stack([load_image(p, crop_face=crop, size=size) for p in img_seq])
        labels = np.array([read_label(p) for p in lbl_seq], dtype=np.float64)
        return {'sequences': images, 'labels': labels}
