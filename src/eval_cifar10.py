from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

from datasets import MEAN, STD, get_dataloaders
from models import load_model
from utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CIFAR-10 model")
    parser.add_argument("--data-dir", type=str, default="./data", help="CIFAR-10 data directory")
    parser.add_argument("--model-path", type=str, default="models/cifar10_resnet18.pth", help="Saved model path")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size for evaluation")
    parser.add_argument("--num-workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--fig-dir", type=str, default="logs", help="Directory to save figures")
    parser.add_argument("--top-k", type=int, default=3, help="Top-k probabilities to display")
    return parser.parse_args()


def denormalize(image: torch.Tensor) -> np.ndarray:
    """Undo normalization for visualization."""
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    img = image * std + mean
    img = torch.clamp(img, 0, 1)
    return img.permute(1, 2, 0).cpu().numpy()


def plot_confusion_matrix(cm: np.ndarray, classes: List[str], fig_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=classes, yticklabels=classes, fmt="g")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path)
    plt.close()


def plot_misclassified(samples, classes: List[str], fig_path: Path) -> None:
    if not samples:
        return
    n = min(len(samples), 9)
    plt.figure(figsize=(10, 10))
    for idx in range(n):
        img, true_label, pred_label = samples[idx]
        plt.subplot(3, 3, idx + 1)
        plt.imshow(denormalize(img))
        plt.title(f"T: {classes[true_label]}\nP: {classes[pred_label]}")
        plt.axis("off")
    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path)
    plt.close()


def evaluate() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    _, _, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        random_crop=False,
        random_flip=False,
    )
    classes = test_loader.dataset.classes  # type: ignore[attr-defined]

    model = load_model(args.model_path, device, name="resnet18", num_classes=10)

    all_preds: list[int] = []
    all_labels: list[int] = []
    misclassified = []

    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = probs.argmax(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            mismatches = preds.ne(labels)
            if mismatches.any():
                for img, true_label, pred_label in zip(images[mismatches], labels[mismatches], preds[mismatches]):
                    misclassified.append(
                        (img.cpu(), int(true_label.cpu().item()), int(pred_label.cpu().item()))
                    )
                    if len(misclassified) >= 9:
                        break
            if len(misclassified) >= 9:
                break

    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=classes)
    accuracy = (np.array(all_preds) == np.array(all_labels)).mean() * 100

    print(f"Test Accuracy: {accuracy:.2f}%")
    print("Classification Report:")
    print(report)

    plot_confusion_matrix(cm, classes, fig_dir / "confusion_matrix.png")
    plot_misclassified(misclassified, classes, fig_dir / "misclassified.png")


if __name__ == "__main__":
    evaluate()
