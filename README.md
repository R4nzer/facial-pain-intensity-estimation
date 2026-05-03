# Spatio-Temporal Neural Networks for Facial Pain Intensity Estimation

A comparative study of spatio-temporal deep learning architectures for automated facial pain intensity estimation on the UNBC-McMaster Shoulder Pain Expression Archive.

## Overview

This project evaluates multiple neural network architectures for pain intensity estimation from facial video sequences:

- **I3D** (Inception-v1 3D): Inflated 3D ConvNet with domain adaptation
- **C3D**: 3D Convolutional Network for spatiotemporal features
- **R(2+1)D**: Factored 3D ResNet separating spatial and temporal convolutions
- **R3D**: Standard 3D ResNet baseline
- **VGG16+LSTM**: CNN-LSTM hybrid for sequence modeling

The models are trained on the UNBC-McMaster dataset with 6-class pain intensity levels (PSPI scale 0-5) using leave-one-subject-out cross-validation.

## Project Structure

```
├── models/                  # Model architectures
│   ├── i3d.py              # Inception-v1 I3D
│   ├── c3d.py              # C3D network
│   ├── r2plus1d.py         # R(2+1)D network
│   ├── r3d.py              # 3D ResNet
│   ├── vgg_lstm.py         # VGG16 + LSTM
│   └── wsda.py             # Weakly Supervised Domain Adaptation wrapper
├── datasets/                # Data loading utilities
│   └── unbc_dataset.py     # UNBC-McMaster dataset (single-frame & sequence)
├── losses/                  # Loss functions
│   └── label_smoothing.py  # Gaussian label smoothing with class weighting
├── evaluation/              # Evaluation metrics
│   └── metrics.py          # PCC, ICC, MMAE
├── utils/                   # Utilities
│   └── argmax.py           # Differentiable soft argmax
├── configs/                 # Configuration files
│   └── unbc_config.yaml    # UNBC dataset and training config
├── train.py                 # Unified training script
├── test.py                  # Testing and evaluation
└── cross_validation.py     # Leave-one-subject-out cross-validation
```

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

This project uses the [UNBC-McMaster Shoulder Pain Expression Archive](https://www.pitt.edu/~emotion/um-spread.htm). Download the dataset and organize it as:

```
UNBC-McMaster/
├── Aligned-Images/
│   ├── ll042/
│   │   ├── ll042t1afaff/
│   │   │   ├── ll042t1afaff001.png
│   │   │   └── ...
│   └── ...
└── Frame_Labels/
    └── PSPI/
        ├── ll042/
        │   ├── ll042t1afaff/
        │   │   ├── 001_clm.txt
        │   │   └── ...
        └── ...
```

## Usage

### Training

```bash
# Train I3D with domain adaptation
python train.py --model i3d --data_root /path/to/Images --label_root /path/to/PSPI \
    --pretrained_weights /path/to/rgb_imagenet.pt --epochs 50

# Train C3D
python train.py --model c3d --data_root /path/to/Images --label_root /path/to/PSPI --lr 1e-4

# Train R(2+1)D
python train.py --model r2plus1d --data_root /path/to/Images --label_root /path/to/PSPI --lr 1e-3

# Train VGG-LSTM for regression
python train.py --model vgg_lstm --mode regression --data_root /path/to/Images --label_root /path/to/PSPI
```

### Testing

```bash
python test.py --model r3d --data_root /path/to/Images --label_root /path/to/PSPI \
    --checkpoint ./output/r3d_best.pth
```

### Cross-Validation

```bash
python train.py --model c3d --subject hs107 --data_root /path/to/Images --label_root /path/to/PSPI
```

## Evaluation Metrics

- **MAE**: Mean Absolute Error
- **MSE**: Mean Squared Error
- **PCC**: Pearson Correlation Coefficient
- **ICC**: Intra-Class Correlation
- **MMAE**: Maximum Mean Absolute Error (ordinal)

## References

- Carreira, J. & Zisserman, A. (2017). *Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset*. CVPR.
- Tran, D. et al. (2018). *A Closer Look at Spatiotemporal Convolutions for Action Recognition*. CVPR.
- Tran, D. et al. (2015). *Learning Spatiotemporal Features with 3D Convolutional Networks*. ICCV.

## License

This project is for academic research purposes.
