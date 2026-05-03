"""Testing script for facial pain intensity estimation."""

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets import UNBCDataset, UNBCSequenceDataset
from evaluation import compute_pcc, compute_icc, compute_mmae
from models import InceptionI3d, C3D, R2Plus1DClassifier, R3DClassifier, VGG16LSTM, I3D_WSDDA
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description='Test pain intensity model')
    parser.add_argument('--model', type=str, default='i3d',
                        choices=['i3d', 'c3d', 'r2plus1d', 'r3d', 'vgg_lstm'])
    parser.add_argument('--mode', type=str, default='classification',
                        choices=['regression', 'classification'])
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--label_root', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--num_classes', type=int, default=6)
    parser.add_argument('--image_size', type=int, default=96)
    parser.add_argument('--batch_size', type=int, default=32)
    return parser.parse_args()


def build_model(args):
    if args.model == 'i3d':
        backbone = InceptionI3d(num_classes=args.num_classes, in_channels=3)
        model = I3D_WSDDA(backbone, num_classes=args.num_classes)
    elif args.model == 'c3d':
        model = C3D(num_classes=args.num_classes)
    elif args.model == 'r2plus1d':
        model = R2Plus1DClassifier(num_classes=args.num_classes)
    elif args.model == 'r3d':
        model = R3DClassifier(num_classes=args.num_classes)
    elif args.model == 'vgg_lstm':
        model = VGG16LSTM(input_size=512, hidden_size=7, num_classes=1)
    return model


def test(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(args).to(device)

    state = torch.load(args.checkpoint, map_location=device)
    if 'model_state_dict' in state:
        model.load_state_dict(state['model_state_dict'])
    else:
        model.load_state_dict(state)
    model.eval()

    all_subjects = [
        'll042', 'jh043', 'jl047', 'aa048', 'bm049', 'dr052', 'fn059', 'ak064',
        'mg066', 'bn080', 'ch092', 'tv095', 'bg096', 'gf097', 'mg101', 'jk103',
        'nm106', 'hs107', 'th108', 'ib109', 'jy115', 'kz120', 'vw121', 'jh123', 'dn124'
    ]

    is_sequence = args.model in ['i3d', 'vgg_lstm']
    image_size = 224 if args.model == 'vgg_lstm' else args.image_size
    DatasetClass = UNBCSequenceDataset if is_sequence else UNBCDataset

    mae_loss = nn.L1Loss()
    mse_loss = nn.MSELoss()

    print(f'\nPer-subject evaluation ({args.model}):\n')
    all_pccs = []
    all_maes = []

    for subject in all_subjects:
        dataset = DatasetClass(
            image_root=args.data_root, label_root=args.label_root,
            subjects=[subject], image_size=image_size
        )
        if len(dataset) == 0:
            continue

        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        preds_list, labels_list = [], []

        with torch.no_grad():
            for batch in loader:
                if is_sequence:
                    inputs = batch['sequences'].to(device)
                    labels = batch['labels']
                    if args.model == 'i3d':
                        inputs = inputs.permute(0, 2, 1, 3, 4)
                else:
                    inputs = batch['image'].to(device)
                    labels = batch['label']

                outputs = model(inputs)

                if args.mode == 'regression':
                    preds_list.extend(outputs.squeeze().cpu().numpy())
                else:
                    probs = torch.softmax(outputs, dim=1)
                    preds_list.extend(torch.argmax(probs, dim=1).cpu().numpy())
                labels_list.extend(labels.numpy())

        preds_arr = np.array(preds_list)
        labels_arr = np.array(labels_list)
        pcc = compute_pcc(preds_list, labels_list)
        mae = mae_loss(torch.tensor(preds_arr, dtype=torch.float32),
                       torch.tensor(labels_arr, dtype=torch.float32)).item()
        mse = mse_loss(torch.tensor(preds_arr, dtype=torch.float32),
                       torch.tensor(labels_arr, dtype=torch.float32)).item()
        icc = compute_icc(preds_list, labels_list)

        all_pccs.append(pcc)
        all_maes.append(mae)
        print(f'{subject}: MAE={mae:.4f} MSE={mse:.4f} PCC={pcc:.4f} ICC={icc:.4f}')

    print(f'\nMean MAE: {np.mean(all_maes):.4f}')
    print(f'Mean PCC: {np.mean(all_pccs):.4f}')


if __name__ == '__main__':
    test(parse_args())
