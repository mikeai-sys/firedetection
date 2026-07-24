#!/usr/bin/env python3
"""
train.py — Train the FireCNN model for fire detection.

Trains a binary classifier (fire vs. no fire) using a PyTorch CNN.
Handles class imbalance via weighted loss and WeightedRandomSampler.

Usage:
    python3 train.py                          # default dataset path
    python3 train.py --data /path/to/dataset  # custom path
    python3 train.py --epochs 50              # more epochs
    python3 train.py --lr 0.0005              # custom learning rate
"""

import os
import sys
import argparse
import time
import copy
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import (
    Dataset,
    DataLoader,
    Subset,
    WeightedRandomSampler,
)
from torch.utils.data.dataset import ConcatDataset
from torchvision import transforms, datasets

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from ml_model.fire_classifier import FireCNN, MODEL_PATH, MODEL_DIR, DEVICE


# ═════════════════════════════════════════════════════════════════════
#  Constants
# ═════════════════════════════════════════════════════════════════════

DEFAULT_DATA_DIR = "/home/user/Downloads/archive/Fire-Detection"
INPUT_SIZE = 224
NUM_WORKERS = 2
PIN_MEMORY = False  # CPU training, no need for pinned memory


# ═════════════════════════════════════════════════════════════════════
#  Transforms
# ═════════════════════════════════════════════════════════════════════

# ImageNet normalization stats
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(
        brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_transform = transforms.Compose([
    transforms.Resize(int(INPUT_SIZE * 1.14)),  # 256
    transforms.CenterCrop(INPUT_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ═════════════════════════════════════════════════════════════════════
#  Dataset helpers
# ═════════════════════════════════════════════════════════════════════

def load_dataset(data_dir: str):
    """
    Load the fire detection dataset using ImageFolder.
    Expects structure:
        data_dir/
            0/  (non-fire)
            1/  (fire)

    Returns:
        full_dataset, class_counts
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    # We need two separate datasets for different transforms
    train_dataset = datasets.ImageFolder(
        data_dir, transform=train_transform
    )
    val_dataset = datasets.ImageFolder(
        data_dir, transform=val_transform
    )

    class_counts = [0, 0]
    for _, label in train_dataset.samples:
        class_counts[label] += 1

    print(f"  Dataset: {data_dir}")
    print(f"    Non-fire (0): {class_counts[0]} images")
    print(f"    Fire     (1): {class_counts[1]} images")
    print(f"    Total:        {sum(class_counts)} images")
    print(f"    Imbalance ratio: 1:{class_counts[0]/max(class_counts[1],1):.1f}")

    return train_dataset, val_dataset, class_counts


def stratified_split(dataset, val_ratio: float = 0.2):
    """
    Perform a stratified train/val split on a dataset.

    Returns:
        train_indices, val_indices
    """
    from sklearn.model_selection import StratifiedShuffleSplit

    labels = [dataset.samples[i][1] for i in range(len(dataset))]
    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio, random_state=42
    )
    train_idx, val_idx = next(sss.split(np.zeros(len(labels)), labels))
    return train_idx, val_idx


def get_weighted_sampler(dataset, indices):
    """
    Create a WeightedRandomSampler to handle class imbalance.
    Samples are weighted inversely proportional to class frequency.
    """
    class_counts = [0, 0]
    for idx in indices:
        label = dataset.samples[idx][1]
        class_counts[label] += 1

    # Weight = 1 / class_frequency
    weights = []
    for idx in indices:
        label = dataset.samples[idx][1]
        weight = 1.0 / max(class_counts[label], 1)
        weights.append(weight)

    sampler = WeightedRandomSampler(
        weights, num_samples=len(indices), replacement=True
    )
    return sampler


# ═════════════════════════════════════════════════════════════════════
#  Training
# ═════════════════════════════════════════════════════════════════════

def train_epoch(model, loader, criterion, optimizer, device):
    """Run one training epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        probs = torch.sigmoid(outputs)
        preds = (probs >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate(model, loader, criterion, device):
    """Run validation."""
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            probs = torch.sigmoid(outputs)
            all_probs.extend(probs.cpu().numpy().flatten().tolist())
            all_labels.extend(labels.cpu().numpy().flatten().tolist())

    epoch_loss = running_loss / len(all_labels)

    # Calculate metrics
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    preds = (all_probs >= 0.5).astype(np.float32)

    accuracy = (preds == all_labels).mean()
    tp = ((preds == 1) & (all_labels == 1)).sum()
    fp = ((preds == 1) & (all_labels == 0)).sum()
    fn = ((preds == 0) & (all_labels == 1)).sum()

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    # ROC-AUC
    from sklearn.metrics import roc_auc_score
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.0

    return epoch_loss, accuracy, precision, recall, f1, auc, all_labels, all_probs


def train(args):
    """Main training routine."""
    print("=" * 60)
    print("  🔥 FireCNN Training")
    print("=" * 60)
    print()
    print(f"  Device:     {DEVICE}")
    print(f"  Epochs:     {args.epochs}")
    print(f"  LR:         {args.lr}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Data:       {args.data}")
    print()

    # ── Load dataset ──────────────────────────────────────────────
    print("[1/6] Loading dataset...")
    train_ds, val_ds, class_counts = load_dataset(args.data)

    # ── Stratified split ──────────────────────────────────────────
    print("[2/6] Creating stratified train/val split (80/20)...")
    train_idx, val_idx = stratified_split(train_ds, val_ratio=0.2)

    # Create subsets with appropriate transforms
    train_subset = Subset(train_ds, train_idx)
    val_subset = Subset(val_ds, val_idx)

    print(f"    Train samples: {len(train_idx)}")
    print(f"    Val samples:   {len(val_idx)}")

    # ── Weighted sampler for class imbalance ─────────────────────
    print("[3/6] Setting up weighted sampler & dataloaders...")
    sampler = get_weighted_sampler(train_ds, train_idx)

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    # ── Create model ──────────────────────────────────────────────
    print("[4/6] Initializing FireCNN model...")
    model = FireCNN(dropout_rate=args.dropout)
    model.to(DEVICE)
    print(f"    Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── Loss, optimizer, scheduler ───────────────────────────────
    # Weighted BCE loss to handle imbalance
    pos_weight = torch.tensor([class_counts[0] / max(class_counts[1], 1)]).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"    Pos weight (class 1): {pos_weight.item():.2f}")

    optimizer = optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5,
    )

    # ── Training loop ─────────────────────────────────────────────
    print("[5/6] Starting training...\n")

    best_loss = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())
    best_epoch = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
        "val_auc": [],
        "lr": [],
    }

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )

        # Validate
        val_loss, val_acc, val_prec, val_rec, val_f1, val_auc, _, _ = validate(
            model, val_loader, criterion, DEVICE
        )

        # Scheduler step
        old_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        if current_lr < old_lr:
            print(f"  → LR reduced from {old_lr:.2e} to {current_lr:.2e}")

        # Save history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_precision"].append(val_prec)
        history["val_recall"].append(val_rec)
        history["val_f1"].append(val_f1)
        history["val_auc"].append(val_auc)
        history["lr"].append(current_lr)

        # Save best model
        if val_loss < best_loss:
            best_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            best_epoch = epoch

        # Print progress
        print(
            f"  Epoch {epoch:3d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} (Acc: {train_acc:.3f}) | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val F1: {val_f1:.3f} | "
            f"Val AUC: {val_auc:.3f} | "
            f"LR: {current_lr:.2e}"
        )

        # Early stopping if loss plateaus for too long
        if current_lr < 1e-7:
            print("  ⚠ Learning rate too small, stopping early.")
            break

    elapsed = time.time() - start_time
    print(f"\n  Training completed in {elapsed/60:.1f} minutes")
    print(f"  Best epoch: {best_epoch} (val loss: {best_loss:.4f})")

    # ── Save best model ──────────────────────────────────────────
    print("[6/6] Saving best model...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(best_model_wts, MODEL_PATH)
    print(f"    Model saved to: {MODEL_PATH}")

    # Load best weights for final evaluation
    model.load_state_dict(best_model_wts)

    # ── Final evaluation ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  📊 Final Evaluation (Validation Set)")
    print("=" * 60)

    val_loss, val_acc, val_prec, val_rec, val_f1, val_auc, all_labels, all_probs = (
        validate(model, val_loader, criterion, DEVICE)
    )

    print(f"  Loss:       {val_loss:.4f}")
    print(f"  Accuracy:   {val_acc:.4f}")
    print(f"  Precision:  {val_prec:.4f}")
    print(f"  Recall:     {val_rec:.4f}")
    print(f"  F1 Score:   {val_f1:.4f}")
    print(f"  ROC-AUC:    {val_auc:.4f}")

    # Confusion matrix
    from sklearn.metrics import confusion_matrix, classification_report

    preds = (np.array(all_probs) >= 0.5).astype(np.int32)
    cm = confusion_matrix(all_labels, preds)
    print(f"\n  Confusion Matrix:")
    print(f"                  Predicted")
    print(f"                 Neg    Pos")
    print(f"  Actual Neg    {cm[0,0]:4d}  {cm[0,1]:4d}")
    print(f"  Actual Pos    {cm[1,0]:4d}  {cm[1,1]:4d}")

    print(f"\n  Classification Report:")
    print(classification_report(all_labels, preds, target_names=["Non-Fire", "Fire"]))

    # ── Plot training curves ─────────────────────────────────────
    plot_training_curves(history, args)
    print(f"\n  ✅ Training complete! Model saved to: {MODEL_PATH}")

    return history


# ═════════════════════════════════════════════════════════════════════
#  Plotting
# ═════════════════════════════════════════════════════════════════════

def plot_training_curves(history, args):
    """Plot and save training curves."""
    figs_dir = os.path.join(PROJECT_ROOT, "training_plots")
    os.makedirs(figs_dir, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)

    # ── Loss ──────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("FireCNN Training Curves", fontsize=16)

    # Loss
    ax = axes[0, 0]
    ax.plot(epochs, history["train_loss"], "b-", label="Train Loss")
    ax.plot(epochs, history["val_loss"], "r-", label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Accuracy
    ax = axes[0, 1]
    ax.plot(epochs, history["val_acc"], "g-", label="Val Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Validation Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # F1 + AUC
    ax = axes[1, 0]
    ax.plot(epochs, history["val_f1"], "m-", label="Val F1")
    ax.plot(epochs, history["val_auc"], "c-", label="Val AUC")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_title("F1 & AUC Scores")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # LR
    ax = axes[1, 1]
    ax.semilogy(epochs, history["lr"], "k-", label="Learning Rate")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("LR")
    ax.set_title("Learning Rate Schedule")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(figs_dir, "training_curves.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Training curves saved to: {plot_path}")


# ═════════════════════════════════════════════════════════════════════
#  CLI
# ═════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train FireCNN for fire detection"
    )
    parser.add_argument(
        "--data", type=str, default=DEFAULT_DATA_DIR,
        help=f"Path to dataset directory (default: {DEFAULT_DATA_DIR})"
    )
    parser.add_argument(
        "--epochs", type=int, default=40,
        help="Number of training epochs (default: 40)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=16,
        help="Batch size (default: 16)"
    )
    parser.add_argument(
        "--lr", type=float, default=0.001,
        help="Initial learning rate (default: 0.001)"
    )
    parser.add_argument(
        "--weight-decay", type=float, default=1e-4,
        help="Weight decay for AdamW (default: 1e-4)"
    )
    parser.add_argument(
        "--dropout", type=float, default=0.3,
        help="Dropout rate (default: 0.3)"
    )
    args = parser.parse_args()

    train(args)
