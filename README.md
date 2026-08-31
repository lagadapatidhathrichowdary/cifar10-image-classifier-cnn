# CIFAR-10 Image Classifier (PyTorch CNN)

Convolutional neural network for 10-class image classification on [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (32×32 RGB: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

## Features

- VGG-style CNN with BatchNorm, dropout, and global average pooling
- Training augmentations: random crop, horizontal flip, color jitter, random erasing
- Channel-wise CIFAR-10 mean/std normalization
- AdamW, label smoothing, gradient clipping, cosine annealing with warmup
- Mixed precision (CUDA), early stopping, and best-checkpoint saving
- Test accuracy, per-class report, and confusion matrix

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python train.py
python train.py --epochs 40
```

CIFAR-10 is downloaded to `data/` on first run. Best weights go to `checkpoints/best.pt`. Loss/accuracy curves are saved under `plots/`.

## Evaluate

```bash
python evaluate.py
python evaluate.py --checkpoint checkpoints/best.pt
```

## Predict a custom image

```bash
python predict.py path\to\image.jpg
```

The image is resized to 32×32, so high-resolution photos are a rough match to CIFAR-10.

## Hyperparameters

See `config.py` (batch size, learning rate, weight decay, dropout, epochs, early-stop patience).

## Project layout

| File | Role |
|------|------|
| `model.py` | `CIFAR10CNN` architecture |
| `dataset.py` | Download, split, preprocess, augment |
| `train.py` | Training loop and checkpointing |
| `evaluate.py` | Test metrics and confusion matrix |
| `predict.py` | Single-image inference |
| `utils.py` | Device, seed, plots, LR schedule |
| `config.py` | Hyperparameters and paths |
