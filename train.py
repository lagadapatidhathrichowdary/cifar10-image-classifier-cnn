"""Train the CIFAR-10 CNN with AMP, cosine LR, and early stopping."""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

import config
from dataset import get_dataloaders
from model import CIFAR10CNN, count_parameters
from utils import (
    cosine_lr_with_warmup,
    get_device,
    plot_history,
    save_checkpoint,
    set_seed,
)


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def run_epoch(
    model: nn.Module,
    loader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scaler: GradScaler,
    train: bool,
) -> Tuple[float, float]:
    model.train(train)
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0
    amp_enabled = config.USE_AMP and device.type == "cuda"

    iterator = tqdm(loader, desc="train" if train else "val", leave=False)
    for images, labels in iterator:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            with autocast(enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()

        batch_acc = accuracy(logits.detach(), labels)
        total_loss += loss.item()
        total_acc += batch_acc
        n_batches += 1
        iterator.set_postfix(loss=f"{loss.item():.3f}", acc=f"{batch_acc:.3f}")

    return total_loss / max(1, n_batches), total_acc / max(1, n_batches)


def train(epochs: int) -> None:
    set_seed()
    device = get_device()
    train_loader, val_loader, _ = get_dataloaders()

    model = CIFAR10CNN().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: cosine_lr_with_warmup(
            epoch,
            config.LEARNING_RATE,
            config.MIN_LR,
            config.WARMUP_EPOCHS,
            epochs,
        ),
    )
    scaler = GradScaler(enabled=config.USE_AMP and device.type == "cuda")

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_acc = 0.0
    patience_left = config.EARLY_STOP_PATIENCE
    best_path = config.CHECKPOINT_DIR / "best.pt"

    print(f"Device: {device}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"Epochs: {epochs} | batch size: {config.BATCH_SIZE}")

    for epoch in range(epochs):
        train_loss, train_acc = run_epoch(
            model, train_loader, device, criterion, optimizer, scaler, train=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, device, criterion, None, scaler, train=False
        )
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch + 1:02d}/{epochs}  "
            f"train loss={train_loss:.4f} acc={train_acc:.4f}  "
            f"val loss={val_loss:.4f} acc={val_acc:.4f}  lr={lr:.2e}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            patience_left = config.EARLY_STOP_PATIENCE
            save_checkpoint(best_path, model, optimizer, epoch + 1, best_acc, history)
            print(f"  saved checkpoint (best val acc={best_acc:.4f})")
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"Early stopping after {epoch + 1} epochs (best val acc={best_acc:.4f})")
                break

    plot_history(history, config.PLOTS_DIR / "training_curves.png")
    print(f"Best validation accuracy: {best_acc:.4f}")
    print(f"Checkpoint: {best_path}")
    print(f"Curves: {config.PLOTS_DIR / 'training_curves.png'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR-10 CNN")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.epochs)
