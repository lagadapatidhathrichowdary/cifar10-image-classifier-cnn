"""Classify a single image with a trained CIFAR-10 CNN."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

import config
from dataset import build_transforms
from model import CIFAR10CNN


def get_device() -> torch.device:
    """Use GPU if available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model_weights(
    model: torch.nn.Module,
    checkpoint_path: str,
    device: torch.device,
):
    """Load trained model weights."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    if "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    return checkpoint


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Predict CIFAR-10 class for an image"
    )

    parser.add_argument(
        "image",
        type=str,
        help="Path to an RGB image",
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(
            config.CHECKPOINT_DIR / "best.pt"
        ),
        help="Path to trained model checkpoint",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of predictions to display",
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # Check image
    # --------------------------------------------------

    path = Path(args.image)

    if not path.exists():
        raise FileNotFoundError(
            f"Image not found: {path}"
        )

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = get_device()

    print("=" * 60)
    print("CIFAR-10 Image Prediction")
    print("=" * 60)

    print(
        f"Device: {device}"
    )

    # --------------------------------------------------
    # Create model
    # --------------------------------------------------

    model = CIFAR10CNN().to(device)

    # --------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------

    print(
        f"Loading model: "
        f"{args.checkpoint}"
    )

    checkpoint = load_model_weights(
        model,
        args.checkpoint,
        device,
    )

    print(
        "Model loaded successfully."
    )

    # --------------------------------------------------
    # Prepare image
    # --------------------------------------------------

    _, eval_transform = build_transforms()

    image = (
        Image.open(path)
        .convert("RGB")
        .resize(
            (
                config.IMAGE_SIZE,
                config.IMAGE_SIZE,
            )
        )
    )

    tensor = (
        eval_transform(image)
        .unsqueeze(0)
        .to(device)
    )

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------

    model.eval()

    with torch.no_grad():

        logits = model(tensor)

        probabilities = torch.softmax(
            logits,
            dim=1,
        ).squeeze(0)

    number_of_predictions = min(
        args.top_k,
        config.NUM_CLASSES,
    )

    topk = torch.topk(
        probabilities,
        k=number_of_predictions,
    )

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print()
    print(
        f"Image: {path}"
    )

    print()

    print("Predictions:")
    print("-" * 40)

    for rank, (
        score,
        index,
    ) in enumerate(
        zip(
            topk.values.tolist(),
            topk.indices.tolist(),
        ),
        start=1,
    ):

        class_name = (
            config.CLASS_NAMES[index]
        )

        print(
            f"{rank}. "
            f"{class_name:<12} "
            f"{score * 100:>7.2f}%"
        )

    print("-" * 40)

    best_index = topk.indices[0].item()
    best_score = topk.values[0].item()

    print()
    print(
        f"Predicted class: "
        f"{config.CLASS_NAMES[best_index]}"
    )

    print(
        f"Confidence: "
        f"{best_score * 100:.2f}%"
    )

    print()
    print(
        "Prediction completed successfully."
    )


if __name__ == "__main__":
    main()