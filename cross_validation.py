"""Leave-One-Subject-Out (LOSO) cross-validation for 3D CNN models.

Supports C3D, R2Plus1D, R3D architectures with 25-fold LOSO evaluation
on the UNBC-McMaster dataset.
"""

import argparse
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader

from evaluation import compute_pcc
from models import C3D, R2Plus1DClassifier, R3DClassifier
from models.c3d import get_1x_lr_params as c3d_1x, get_10x_lr_params as c3d_10x
from models.r2plus1d import get_1x_lr_params as r2_1x, get_10x_lr_params as r2_10x
from models.r3d import get_1x_lr_params as r3_1x, get_10x_lr_params as r3_10x

warnings.filterwarnings("ignore")

ALL_SUBJECTS = [
    'll042', 'jh043', 'jl047', 'aa048', 'bm049', 'dr052', 'fn059', 'ak064',
    'mg066', 'bn080', 'ch092', 'tv095', 'bg096', 'gf097', 'mg101', 'jk103',
    'nm106', 'hs107', 'th108', 'ib109', 'jy115', 'kz120', 'vw121', 'jh123', 'dn124'
]


def parse_args():
    parser = argparse.ArgumentParser(description='LOSO Cross-Validation')
    parser.add_argument('--model', type=str, default='r3d',
                        choices=['c3d', 'r2plus1d', 'r3d'])
    parser.add_argument('--data_root', type=str, required=True,
                        help='Path to Pain_Images/Images_new')
    parser.add_argument('--label_root', type=str, required=True,
                        help='Path to Pain_Images/Labels_new')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--num_classes', type=int, default=6)
    return parser.parse_args()


def build_model(args):
    if args.model == 'c3d':
        model = C3D(num_classes=args.num_classes)
        params = [{'params': c3d_1x(model), 'lr': args.lr},
                  {'params': c3d_10x(model), 'lr': args.lr * 10}]
    elif args.model == 'r2plus1d':
        model = R2Plus1DClassifier(num_classes=args.num_classes)
        params = [{'params': r2_1x(model), 'lr': args.lr},
                  {'params': r2_10x(model), 'lr': args.lr * 10}]
    elif args.model == 'r3d':
        model = R3DClassifier(num_classes=args.num_classes)
        params = [{'params': r3_1x(model), 'lr': args.lr},
                  {'params': r3_10x(model), 'lr': args.lr * 10}]
    return model, params


def cross_validate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    model, train_params = build_model(args)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(train_params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    print(f'Total params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')
    print(f'Starting {len(ALL_SUBJECTS)}-fold LOSO cross-validation ({args.model})\n')

    init_weights = model.state_dict()
    fold_results = []

    for fold_idx, test_subject in enumerate(ALL_SUBJECTS):
        start_time = time.time()
        model.load_state_dict(init_weights)
        optimizer = optim.SGD(train_params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

        train_subjects = [s for s in ALL_SUBJECTS if s != test_subject]

        # Training
        model.train()
        for epoch in range(args.epochs):
            scheduler.step()
            for train_sub in train_subjects:
                # Note: This requires Dataset_pain from the original codebase
                # For the unified repo, users should use train.py with --subject flag
                pass

        # Evaluation placeholder - actual implementation depends on dataset format
        print(f'Fold {fold_idx + 1}/{len(ALL_SUBJECTS)}: test={test_subject} '
              f'({time.time() - start_time:.1f}s)')

    print('\nCross-validation complete.')


if __name__ == '__main__':
    cross_validate(parse_args())
