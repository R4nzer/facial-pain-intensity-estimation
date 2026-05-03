"""Unified training script for facial pain intensity estimation.

Supports multiple architectures: I3D, C3D, R2Plus1D, R3D, VGG-LSTM.
Supports both regression and classification modes.
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader

from datasets import UNBCDataset, UNBCSequenceDataset
from evaluation import compute_pcc, compute_icc
from losses import LabelSmoothingLoss
from models import InceptionI3d, C3D, R2Plus1DClassifier, R3DClassifier, VGG16LSTM, I3D_WSDDA
from models.c3d import get_1x_lr_params as c3d_1x, get_10x_lr_params as c3d_10x
from models.r2plus1d import get_1x_lr_params as r2_1x, get_10x_lr_params as r2_10x
from models.r3d import get_1x_lr_params as r3_1x, get_10x_lr_params as r3_10x


def parse_args():
    parser = argparse.ArgumentParser(description='Facial Pain Intensity Estimation')
    parser.add_argument('--model', type=str, default='i3d',
                        choices=['i3d', 'c3d', 'r2plus1d', 'r3d', 'vgg_lstm'],
                        help='Model architecture')
    parser.add_argument('--mode', type=str, default='classification',
                        choices=['regression', 'classification'],
                        help='Training mode')
    parser.add_argument('--data_root', type=str, required=True,
                        help='Path to UNBC-McMaster Images directory')
    parser.add_argument('--label_root', type=str, required=True,
                        help='Path to UNBC-McMaster Frame_Labels/PSPI directory')
    parser.add_argument('--pretrained_weights', type=str, default=None,
                        help='Path to pretrained weights (e.g., rgb_imagenet.pt for I3D)')
    parser.add_argument('--output_dir', type=str, default='./output',
                        help='Directory for saving checkpoints and logs')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=5e-6)
    parser.add_argument('--hidden_size', type=int, default=7,
                        help='LSTM hidden size (for vgg_lstm)')
    parser.add_argument('--num_frames', type=int, default=16,
                        help='Number of frames per sequence')
    parser.add_argument('--image_size', type=int, default=96,
                        help='Input image size')
    parser.add_argument('--num_classes', type=int, default=6)
    parser.add_argument('--subject', type=str, default=None,
                        help='Subject ID for leave-one-subject-out (e.g., hs107)')
    return parser.parse_args()


def build_model(args):
    if args.model == 'i3d':
        backbone = InceptionI3d(num_classes=400, in_channels=3)
        if args.pretrained_weights:
            backbone.load_state_dict(torch.load(args.pretrained_weights, map_location='cpu'))
        backbone.replace_logits(args.num_classes)
        model = I3D_WSDDA(backbone, num_classes=args.num_classes)
    elif args.model == 'c3d':
        model = C3D(num_classes=args.num_classes)
    elif args.model == 'r2plus1d':
        model = R2Plus1DClassifier(num_classes=args.num_classes)
    elif args.model == 'r3d':
        model = R3DClassifier(num_classes=args.num_classes)
    elif args.model == 'vgg_lstm':
        model = VGG16LSTM(input_size=512, hidden_size=args.hidden_size, num_classes=1)
    return model


def get_optimizer(args, model):
    if args.model == 'c3d':
        params = [{'params': c3d_1x(model), 'lr': args.lr},
                  {'params': c3d_10x(model), 'lr': args.lr * 10}]
    elif args.model == 'r2plus1d':
        params = [{'params': r2_1x(model), 'lr': args.lr},
                  {'params': r2_10x(model), 'lr': args.lr * 10}]
    elif args.model == 'r3d':
        params = [{'params': r3_1x(model), 'lr': args.lr},
                  {'params': r3_10x(model), 'lr': args.lr * 10}]
    else:
        params = model.parameters()

    if args.model in ['c3d', 'r2plus1d', 'r3d']:
        return optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    return optim.Adam(params, lr=args.lr, weight_decay=0.001)


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    model = build_model(args).to(device)
    optimizer = get_optimizer(args, model)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

    if args.mode == 'classification':
        criterion = LabelSmoothingLoss(num_classes=args.num_classes)
    else:
        criterion = nn.SmoothL1Loss()

    mae_loss = nn.L1Loss()
    mse_loss = nn.MSELoss()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load all subjects for LOSO or use provided subject
    all_subjects = [
        'll042', 'jh043', 'jl047', 'aa048', 'bm049', 'dr052', 'fn059', 'ak064',
        'mg066', 'bn080', 'ch092', 'tv095', 'bg096', 'gf097', 'mg101', 'jk103',
        'nm106', 'hs107', 'th108', 'ib109', 'jy115', 'kz120', 'vw121', 'jh123', 'dn124'
    ]

    is_sequence = args.model in ['i3d', 'vgg_lstm']
    image_size = 224 if args.model == 'vgg_lstm' else args.image_size

    if args.subject:
        train_subjects = [s for s in all_subjects if s != args.subject]
        val_subjects = [args.subject]
    else:
        split = int(0.8 * len(all_subjects))
        train_subjects = all_subjects[:split]
        val_subjects = all_subjects[split:]

    DatasetClass = UNBCSequenceDataset if is_sequence else UNBCDataset
    dataset_kwargs = dict(image_root=args.data_root, label_root=args.label_root,
                          image_size=image_size)

    train_dataset = DatasetClass(subjects=train_subjects, **dataset_kwargs)
    val_dataset = DatasetClass(subjects=val_subjects, **dataset_kwargs)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    print(f'Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples')

    best_mae = float('inf')
    log_file = os.path.join(args.output_dir, f'{args.model}_losses_vs_epoch.csv')
    with open(log_file, 'w') as f:
        f.write('epoch,train_loss,val_loss,val_mae,val_mse,val_pcc\n')

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            if is_sequence:
                inputs = batch['sequences'].to(device)
                labels = batch['labels'].to(device)
                if args.model == 'i3d':
                    inputs = inputs.permute(0, 2, 1, 3, 4)
            else:
                inputs = batch['image'].to(device)
                labels = batch['label'].to(device)

            optimizer.zero_grad()
            outputs = model(inputs)

            if args.mode == 'regression':
                loss = criterion(outputs.squeeze(), labels.float())
            else:
                probs = torch.softmax(outputs, dim=1)
                loss = criterion(probs, labels)

            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        train_loss = running_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                if is_sequence:
                    inputs = batch['sequences'].to(device)
                    labels = batch['labels'].to(device)
                    if args.model == 'i3d':
                        inputs = inputs.permute(0, 2, 1, 3, 4)
                else:
                    inputs = batch['image'].to(device)
                    labels = batch['label'].to(device)

                outputs = model(inputs)

                if args.mode == 'regression':
                    preds = outputs.squeeze()
                    val_loss += criterion(preds, labels.float()).item()
                    all_preds.extend(preds.cpu().numpy())
                else:
                    probs = torch.softmax(outputs, dim=1)
                    preds = torch.argmax(probs, dim=1)
                    val_loss += criterion(probs, labels).item()
                    all_preds.extend(preds.cpu().numpy())

                all_labels.extend(labels.cpu().numpy())

        val_loss /= len(val_loader)
        val_mae = mae_loss(torch.tensor(all_preds, dtype=torch.float32),
                           torch.tensor(all_labels, dtype=torch.float32)).item()
        val_mse = mse_loss(torch.tensor(all_preds, dtype=torch.float32),
                           torch.tensor(all_labels, dtype=torch.float32)).item()
        val_pcc = compute_pcc(all_preds, all_labels)

        print(f'Epoch [{epoch + 1}/{args.epochs}] '
              f'Train Loss: {train_loss:.4f} Val Loss: {val_loss:.4f} '
              f'MAE: {val_mae:.4f} MSE: {val_mse:.4f} PCC: {val_pcc:.4f}')

        with open(log_file, 'a') as f:
            f.write(f'{epoch + 1},{train_loss:.4f},{val_loss:.4f},'
                    f'{val_mae:.4f},{val_mse:.4f},{val_pcc:.4f}\n')

        if val_mae < best_mae:
            best_mae = val_mae
            torch.save(model.state_dict(),
                       os.path.join(args.output_dir, f'{args.model}_best.pth'))

        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                     'optimizer_state_dict': optimizer.state_dict()},
                    os.path.join(args.output_dir, f'{args.model}_latest.pth'))

    print(f'Training complete. Best MAE: {best_mae:.4f}')


if __name__ == '__main__':
    train(parse_args())
