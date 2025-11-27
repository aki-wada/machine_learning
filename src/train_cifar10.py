from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Tuple

import torch
from torch import nn, optim
from torch.optim.lr_scheduler import LambdaLR, SequentialLR, StepLR
from tqdm import tqdm

from datasets import get_dataloaders
from models import get_model
from utils import TrainConfig, get_device, get_logger, save_checkpoint, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR-10 classifier (ResNet-18)")
    parser.add_argument("--data-dir", type=str, default="./data", help="Directory to store CIFAR-10")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="Weight decay")
    parser.add_argument(
        "--optimizer", type=str, default="sgd", choices=["sgd", "adam", "adamw", "rmsprop"], help="Optimizer choice"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--model-name", type=str, default="resnet18", help="Model architecture")
    parser.add_argument("--model-out", type=str, default="models/cifar10_resnet18.pth", help="Path to save best model")
    parser.add_argument("--log-file", type=str, default="logs/training.log", help="Training log file")
    parser.add_argument("--num-workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument("--no-crop", action="store_true", help="Disable RandomCrop")
    parser.add_argument("--no-flip", action="store_true", help="Disable RandomHorizontalFlip")
    parser.add_argument("--log-interval", type=int, default=50, help="Logging interval (batches) when tqdm disabled")
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum for SGD/RMSprop")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing for CE loss")
    parser.add_argument(
        "--scheduler",
        type=str,
        default="step",
        choices=["step", "cosine", "exponential", "none"],
        help="LR scheduler type",
    )
    parser.add_argument("--step-size", type=int, default=30, help="StepLR step_size or total_iters (Linear)")
    parser.add_argument("--gamma", type=float, default=0.1, help="Gamma for StepLR/ExponentialLR")
    parser.add_argument("--warmup-epochs", type=int, default=0, help="Warmup epochs before main scheduler")
    parser.add_argument("--run-name", type=str, default=None, help="Custom run name (otherwise timestamp)")
    return parser.parse_args()


def evaluate(
    model: nn.Module, loader: torch.utils.data.DataLoader, criterion: nn.Module, device: torch.device
) -> Tuple[float, float]:
    """Evaluate model and return loss and top-1 accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    avg_loss = total_loss / total
    acc = 100.0 * correct / total
    return avg_loss, acc


def train() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    logger = get_logger(args.log_file)

    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        optimizer=args.optimizer,
        weight_decay=args.weight_decay,
        model_name=args.model_name,
    )
    logger.info(f"Hyperparams: {config}")
    logger.info(f"Using device: {device}")

    # Run directory for artifacts
    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path("logs") / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.csv"
    config_path = run_dir / "config.json"
    with config_path.open("w") as f:
        json.dump(vars(args), f, indent=2)

    train_loader, val_loader, _ = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        random_crop=not args.no_crop,
        random_flip=not args.no_flip,
    )

    model = get_model(name=args.model_name, num_classes=10)
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    use_tqdm = sys.stdout.isatty()
    if args.optimizer == "sgd":
        optimizer = optim.SGD(
            model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=True
        )
    elif args.optimizer == "adam":
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == "rmsprop":
        optimizer = optim.RMSprop(
            model.parameters(), lr=args.lr, alpha=0.99, momentum=args.momentum, weight_decay=args.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    # Scheduler selection with optional warmup
    if args.scheduler == "step":
        main_sched = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    elif args.scheduler == "cosine":
        main_sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0)
    elif args.scheduler == "exponential":
        main_sched = optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.gamma)
    elif args.scheduler == "none":
        main_sched = LambdaLR(optimizer, lambda _: 1.0)
    else:
        raise ValueError(f"Unknown scheduler: {args.scheduler}")

    if args.warmup_epochs > 0:
        warmup = LambdaLR(optimizer, lambda epoch: float(epoch + 1) / float(args.warmup_epochs))
        scheduler = SequentialLR(optimizer, schedulers=[warmup, main_sched], milestones=[args.warmup_epochs])
    else:
        scheduler = main_sched

    best_val_acc = 0.0
    model_out = Path(args.model_out)
    metrics_file = metrics_path.open("w", newline="")
    writer = csv.writer(metrics_file)
    writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{args.epochs}",
            ncols=80,
            disable=not use_tqdm,
            leave=False,
        )
        iterator = progress if use_tqdm else enumerate(train_loader, start=1)
        for batch_idx, (images, labels) in iterator:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

            if use_tqdm:
                progress.set_postfix({"loss": f"{loss.item():.4f}"})
            else:
                if batch_idx % max(1, args.log_interval) == 0:
                    logger.info(
                        f"Epoch {epoch:03d} Batch {batch_idx:04d} "
                        f"| loss {loss.item():.4f} | running acc {100.0 * correct / total:.2f}%"
                    )

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        logger.info(
            f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%"
        )
        writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc])
        metrics_file.flush()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model.state_dict(), model_out)
            logger.info(f"Saved new best model to {model_out} (Val Acc: {best_val_acc:.2f}%)")

    logger.info(f"Training complete. Best Val Acc: {best_val_acc:.2f}%")
    metrics_file.close()


if __name__ == "__main__":
    train()
