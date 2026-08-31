"""Evaluate a trained CIFAR-10 CNN checkpoint without sklearn or matplotlib."""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn

import config
from dataset import get_dataloaders
from model import CIFAR10CNN


def get_device() -> torch.device:
    """Use CUDA if available, otherwise CPU."""

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def load_model_weights(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
):
    """Load model weights from a checkpoint."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    # Handle the checkpoint format used by the project.
    if "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        # In case the checkpoint itself is the state dictionary.
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    return checkpoint


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader,
    device: torch.device,
):
    """Run the model on the test set."""

    model.eval()

    y_true = []
    y_pred = []

    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True,
        )

        labels = labels.to(
            device,
            non_blocking=True,
        )

        logits = model(images)

        predictions = logits.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        y_true.append(
            labels.cpu().numpy()
        )

        y_pred.append(
            predictions.cpu().numpy()
        )

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    accuracy = correct / max(1, total)

    return y_true, y_pred, accuracy


def print_classification_report(
    y_true,
    y_pred,
):
    """Print precision, recall and F1 without scikit-learn."""

    print()
    print("Classification Report")
    print("=" * 75)

    print(
        f"{'Class':<15}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1-Score':>12}"
        f"{'Support':>12}"
    )

    print("-" * 75)

    precisions = []
    recalls = []
    f1_scores = []

    for class_index, class_name in enumerate(
        config.CLASS_NAMES
    ):

        true_positive = np.sum(
            (y_true == class_index)
            & (y_pred == class_index)
        )

        false_positive = np.sum(
            (y_true != class_index)
            & (y_pred == class_index)
        )

        false_negative = np.sum(
            (y_true == class_index)
            & (y_pred != class_index)
        )

        support = np.sum(
            y_true == class_index
        )

        precision = (
            true_positive
            / max(
                1,
                true_positive + false_positive,
            )
        )

        recall = (
            true_positive
            / max(
                1,
                true_positive + false_negative,
            )
        )

        f1_score = (
            2 * precision * recall
            / max(
                1e-12,
                precision + recall,
            )
        )

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1_score)

        print(
            f"{class_name:<15}"
            f"{precision:>12.4f}"
            f"{recall:>12.4f}"
            f"{f1_score:>12.4f}"
            f"{support:>12}"
        )

    print("-" * 75)

    print(
        f"{'Macro Avg':<15}"
        f"{np.mean(precisions):>12.4f}"
        f"{np.mean(recalls):>12.4f}"
        f"{np.mean(f1_scores):>12.4f}"
    )

    print("=" * 75)


def print_per_class_accuracy(
    y_true,
    y_pred,
):
    """Print accuracy for each CIFAR-10 class."""

    print()
    print("Per-Class Accuracy")
    print("=" * 55)

    for class_index, class_name in enumerate(
        config.CLASS_NAMES
    ):

        mask = y_true == class_index

        total = np.sum(mask)

        correct = np.sum(
            y_pred[mask] == class_index
        )

        accuracy = (
            correct / max(1, total)
        )

        print(
            f"{class_name:<15}: "
            f"{accuracy * 100:.2f}% "
            f"({correct}/{total})"
        )

    print("=" * 55)


def print_confusion_matrix(
    y_true,
    y_pred,
):
    """Print confusion matrix in the terminal."""

    num_classes = len(
        config.CLASS_NAMES
    )

    matrix = np.zeros(
        (num_classes, num_classes),
        dtype=int,
    )

    for true_label, predicted_label in zip(
        y_true,
        y_pred,
    ):
        matrix[
            true_label,
            predicted_label,
        ] += 1

    print()
    print("Confusion Matrix")
    print("=" * 90)

    print(
        f"{'True / Pred':<15}",
        end="",
    )

    for class_name in config.CLASS_NAMES:
        print(
            f"{class_name[:7]:>8}",
            end="",
        )

    print()

    print("-" * 90)

    for i, class_name in enumerate(
        config.CLASS_NAMES
    ):

        print(
            f"{class_name:<15}",
            end="",
        )

        for j in range(num_classes):
            print(
                f"{matrix[i, j]:>8}",
                end="",
            )

        print()

    print("=" * 90)


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate CIFAR-10 CNN"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(
            config.CHECKPOINT_DIR
            / "best.pt"
        ),
        help="Path to trained checkpoint",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("CIFAR-10 CNN Evaluation")
    print("=" * 60)

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = get_device()

    print(
        f"Device: {device}"
    )

    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------

    print(
        "Loading CIFAR-10 test dataset..."
    )

    _, _, test_loader = (
        get_dataloaders()
    )

    print(
        "Test dataset loaded."
    )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    print(
        "Creating CNN model..."
    )

    model = CIFAR10CNN().to(device)

    # --------------------------------------------------
    # Checkpoint
    # --------------------------------------------------

    print()
    print(
        "Loading checkpoint:"
    )
    print(
        args.checkpoint
    )

    checkpoint = load_model_weights(
        model,
        args.checkpoint,
        device,
    )

    print(
        "Checkpoint loaded successfully."
    )

    # --------------------------------------------------
    # Evaluation
    # --------------------------------------------------

    print()
    print(
        "Evaluating model..."
    )

    y_true, y_pred, accuracy = (
        collect_predictions(
            model,
            test_loader,
            device,
        )
    )

    epoch = checkpoint.get(
        "epoch",
        "unknown",
    )

    best_acc = checkpoint.get(
        "best_acc",
        0.0,
    )

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)

    print(
        f"Loaded epoch: {epoch}"
    )

    print(
        f"Best validation accuracy: "
        f"{best_acc:.4f} "
        f"({best_acc * 100:.2f}%)"
    )

    print(
        f"Test accuracy: "
        f"{accuracy:.4f} "
        f"({accuracy * 100:.2f}%)"
    )

    print("=" * 60)

    # --------------------------------------------------
    # Detailed results
    # --------------------------------------------------

    print_classification_report(
        y_true,
        y_pred,
    )

    print_per_class_accuracy(
        y_true,
        y_pred,
    )

    print_confusion_matrix(
        y_true,
        y_pred,
    )

    print()
    print("=" * 60)
    print(
        "Evaluation completed successfully."
    )
    print("=" * 60)


if __name__ == "__main__":
    main()