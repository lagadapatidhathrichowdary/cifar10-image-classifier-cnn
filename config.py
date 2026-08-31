"""Training and data hyperparameters for the CIFAR-10 CNN classifier."""

import os
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"
PLOTS_DIR = ROOT / "plots"

# CIFAR-10
NUM_CLASSES = 10
CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
IMAGE_SIZE = 32
# Channel-wise mean/std computed on the CIFAR-10 training set
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# Data loading (Windows is more stable with 0 workers)
BATCH_SIZE = 128
NUM_WORKERS = 0 if os.name == "nt" else 2
VAL_SPLIT = 0.1
SEED = 42

# Model
DROPOUT = 0.3

# Optimization
EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.1
GRAD_CLIP_NORM = 1.0

# Scheduler (cosine annealing with warmup)
WARMUP_EPOCHS = 3
MIN_LR = 1e-5

# Regularization / early stopping
EARLY_STOP_PATIENCE = 8
USE_AMP = True
