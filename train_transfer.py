#!/usr/bin/env python3
"""
train_transfer.py — Train FireTransferCNN (MobileNetV3-Small) for fire detection.

3-phase training strategy:
  Phase 1: Frozen backbone, train classifier head only (5 epochs)
  Phase 2: Full fine-tuning with cosine annealing (25 epochs)
  Phase 3: Gradual focal increase on hard examples (5 epochs)

Usage:
    python3 train_transfer.py
    python3 train_transfer.py --epochs-phase2 20
    python3 train_transfer.py --lr-backbone 5e-5
"""

import os
import sys
import argparse
import time
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms, datasets
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from ml_model.fire_classifier_transfer import (
    FireTransferCNN, FocalLoss, MODEL_PATH as TRANSFER_MODEL_PATH, MODEL_DIR
)
from ml_model.config import TrainingConfig
from ml_model.fire_classifier import DEVICE

# ═════════════════════════════════════════════════════════════════════
#  Constants
# ═════════════════════════════════════════════════════════════════════

DEFAULT_DATA_DIR = "/home/user/Downloads/archive/Fire-Detection"
INPUT_SIZE = 224
NUM_WORKERS = 2

# ImageNet stats (used by MobileNetV3 pretrained)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def make_transforms(cfg: TrainingConfig, phase: str = "train"):
    """Create data transforms for training or validation."""
    if phase == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(
                INPUT_SIZE, scale=(cfg.aug_scale_min, 1.0)
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=cfg.aug_rotation),
            transforms.ColorJitter(
                brightness=cfg.aug_brightness,
                contrast=cfg.aug_contrast,
                saturation=cfg.aug_saturation,
                hue=cfg.aug_hue,
            ),
            transforms.RandomAffine(
                degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)
            ),
            transforms.RandomPerspective(
                distortion_scale=cfg.aug_perspective, p=0.3
            ),
            transforms.GaussianBlur(kernel_size=cfg.aug_blur_kernel, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(INPUT_SIZE * 1.14)),  # 256
            transforms.CenterCrop(INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


def load_dataset(data_dir: str):
    """Load dataset using ImageFolder (no transform yet)."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset not found: {data_dir}")

    # Load once to get samples, we'll apply transforms in Subset
    dataset = datasets.ImageFolder(data_dir)
    class_counts = [0, 0]
    for _, label in dataset.samples:
        class_counts[label] += 1
    return dataset, class_counts


def stratified_split(dataset, val_ratio: float = 0.2):
    """Stratified train/val split."""
    from sklearn.model_selection import StratifiedShuffleSplit
    labels = [s[1] for s in dataset.samples]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=42)
    train_idx, val_idx = next(sss.split(np.zeros(len(labels)), labels))
    return train_idx, val_idx


def get_weighted_sampler(dataset, indices):
    """WeightedRandomSampler for class imbalance."""
    class_counts = [0, 0]
    for idx in indices:
        class_counts[dataset.samples[idx][1]] += 1
    weights = []
    for idx in indices:
        label = dataset.samples[idx][1]
        weights.append(1.0 / max(class_counts[label], 1))
    return WeightedRandomSampler(weights, num_samples=len(indices), replacement=True)


# ═════════════════════════════════════════════════════════════════════
#  Training functions
# ═════════════════════════════════════════════════════════════════════

def train_epoch(model, loader, criterion, optimizer, device, clip_norm=1.0):
    """Train for one epoch."""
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

        # Gradient clipping for stable fine-tuning
        if clip_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm)

        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        probs = torch.sigmoid(outputs)
        preds = (probs >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def validate(model, loader, criterion, device):
    """Validate and compute metrics."""
    model.eval()
    running_loss = 0.0
    all_labels, all_probs = [], []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            probs = torch.sigmoid(outputs)
            all_probs.extend(probs.cpu().numpy().flatten().tolist())
            all_labels.extend(labels.cpu().numpy().flatten().tolist())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    loss = running_loss / len(all_labels)

    preds = (all_probs >= 0.5).astype(np.float32)
    accuracy = (preds == all_labels).mean()
    tp = ((preds == 1) & (all_labels == 1)).sum()
    fp = ((preds == 1) & (all_labels == 0)).sum()
    fn = ((preds == 0) & (all_labels == 1)).sum()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    from sklearn.metrics import roc_auc_score
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.0

    return loss, accuracy, precision, recall, f1, auc, all_labels, all_probs


def find_optimal_threshold(labels, probs):
    """Find threshold maximizing Youden's J statistic (TPR - FPR)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(labels, probs)
    youden_j = tpr - fpr
    best_idx = np.argmax(youden_j)
    return float(thresholds[best_idx]), {
        "J": float(youden_j[best_idx]),
        "tpr": float(tpr[best_idx]),
        "fpr": float(fpr[best_idx]),
        "threshold": float(thresholds[best_idx]),
    }


# ═════════════════════════════════════════════════════════════════════
#  Plotting
# ═════════════════════════════════════════════════════════════════════

def plot_curves(history, save_path):
    """Plot training curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("FireTransferCNN Training Curves", fontsize=16)

    ax = axes[0, 0]
    ax.plot(epochs, history["train_loss"], "b-", label="Train Loss")
    ax.plot(epochs, history["val_loss"], "r-", label="Val Loss")
    ax.axvline(x=history.get("phase1_end", 0), color="gray", linestyle="--", alpha=0.5, label="Phase 1 end")
    ax.axvline(x=history.get("phase2_end", 0), color="gray", linestyle=":", alpha=0.5, label="Phase 2 end")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("Loss Curves")
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(epochs, history["val_acc"], "g-", label="Val Accuracy")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy"); ax.set_title("Validation Accuracy")
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(epochs, history["val_f1"], "m-", label="Val F1")
    ax.plot(epochs, history["val_auc"], "c-", label="Val AUC")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score"); ax.set_title("F1 & AUC")
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(epochs, history["val_precision"], "orange", label="Precision")
    ax.plot(epochs, history["val_recall"], "purple", label="Recall")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score"); ax.set_title("Precision & Recall")
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ═════════════════════════════════════════════════════════════════════
#  Main training
# ═════════════════════════════════════════════════════════════════════

def train(args):
    cfg = TrainingConfig()
    if args.epochs_phase2:
        cfg.epochs_phase2 = args.epochs_phase2
    if args.lr_backbone:
        cfg.lr_backbone = args.lr_backbone

    device = DEVICE
    print("=" * 60)
    print("  🔥 FireTransferCNN Training (3-Phase)")
    print("  MobileNetV3-Small | Focal Loss | CPU")
    print("=" * 60)
    print(f"  Device: {device}")
    print(f"  Phase 1 (frozen backbone): {cfg.epochs_phase1} epochs")
    print(f"  Phase 2 (full fine-tune):  {cfg.epochs_phase2} epochs")
    print(f"  Phase 3 (focal gradual):   {cfg.epochs_phase3} epochs")
    print(f"  Total:                     {cfg.epochs_phase1 + cfg.epochs_phase2 + cfg.epochs_phase3} epochs")
    print()

    # ── Step 1: Load dataset ──────────────────────────────────────
    print("[1/7] Loading dataset...")
    dataset, class_counts = load_dataset(args.data)
    print(f"    Non-fire (0): {class_counts[0]}")
    print(f"    Fire     (1): {class_counts[1]}")
    print(f"    Total:        {sum(class_counts)}")

    # ── Step 2: Stratified split ──────────────────────────────────
    print("[2/7] Stratified train/val split (80/20)...")
    train_idx, val_idx = stratified_split(dataset, val_ratio=cfg.val_ratio)
    print(f"    Train: {len(train_idx)}, Val: {len(val_idx)}")

    # Apply transforms via Subset (using the untransformed base dataset)
    train_transform = make_transforms(cfg, "train")
    val_transform = make_transforms(cfg, "val")

    # We need separate dataset instances for different transforms
    train_ds = datasets.ImageFolder(args.data, transform=train_transform)
    val_ds = datasets.ImageFolder(args.data, transform=val_transform)

    train_subset = Subset(train_ds, train_idx)
    val_subset = Subset(val_ds, val_idx)

    # ── Step 3: Data loaders ──────────────────────────────────────
    print("[3/7] Creating weighted sampler & dataloaders...")
    sampler = get_weighted_sampler(dataset, train_idx)
    train_loader = DataLoader(
        train_subset, batch_size=args.batch_size, sampler=sampler,
        num_workers=NUM_WORKERS,
    )
    val_loader = DataLoader(
        val_subset, batch_size=args.batch_size, shuffle=False,
        num_workers=NUM_WORKERS,
    )

    # ── Step 4: Create model ──────────────────────────────────────
    print("[4/7] Initializing FireTransferCNN...")
    model = FireTransferCNN(dropout_rate=cfg.dropout_rate, freeze_backbone=True)
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    Total params: {total_params:,}")
    print(f"    Trainable (Phase 1): {trainable_params:,}")

    # ── Step 5: Loss ──────────────────────────────────────────────
    print("[5/7] Setting up Focal Loss...")
    criterion = FocalLoss(alpha=cfg.focal_alpha, gamma=cfg.focal_gamma)
    print(f"    Focal Loss: alpha={cfg.focal_alpha}, gamma={cfg.focal_gamma}")

    # ── Step 6: Training ──────────────────────────────────────────
    print("[6/7] Starting 3-phase training...\n")

    history = {
        "train_loss": [], "val_loss": [],
        "val_acc": [], "val_precision": [], "val_recall": [],
        "val_f1": [], "val_auc": [], "lr": [],
    }
    best_val_loss = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())
    best_epoch = 0
    start_time = time.time()
    global_epoch = 0

    # ── Phase 1: Frozen backbone ──────────────────────────────────
    print(f"\n{'='*40}")
    print(f"  Phase 1: Frozen Backbone ({cfg.epochs_phase1} epochs)")
    print(f"{'='*40}")

    model.freeze_backbone()  # ensure frozen
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.lr_head, weight_decay=cfg.weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs_phase1, eta_min=1e-6
    )

    for epoch in range(1, cfg.epochs_phase1 + 1):
        global_epoch += 1
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_prec, val_rec, val_f1, val_auc, _, _ = validate(
            model, val_loader, criterion, device
        )
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_precision"].append(val_prec)
        history["val_recall"].append(val_rec)
        history["val_f1"].append(val_f1)
        history["val_auc"].append(val_auc)
        history["lr"].append(current_lr)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            best_epoch = global_epoch

        print(f"  P1-Epoch {epoch:2d}/{cfg.epochs_phase1} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Acc: {val_acc:.3f} | F1: {val_f1:.3f} | AUC: {val_auc:.3f}")

    history["phase1_end"] = global_epoch

    # ── Phase 2: Full fine-tuning ─────────────────────────────────
    print(f"\n{'='*40}")
    print(f"  Phase 2: Full Fine-Tuning ({cfg.epochs_phase2} epochs)")
    print(f"{'='*40}")

    model.unfreeze_backbone()
    optimizer = optim.AdamW([
        {"params": model.backbone.parameters(), "lr": cfg.lr_backbone},
        {"params": model.classifier.parameters(), "lr": cfg.lr_head},
    ], weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs_phase2, eta_min=1e-6
    )

    for epoch in range(1, cfg.epochs_phase2 + 1):
        global_epoch += 1
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_prec, val_rec, val_f1, val_auc, _, _ = validate(
            model, val_loader, criterion, device
        )
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_precision"].append(val_prec)
        history["val_recall"].append(val_rec)
        history["val_f1"].append(val_f1)
        history["val_auc"].append(val_auc)
        history["lr"].append(current_lr)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            best_epoch = global_epoch

        print(f"  P2-Epoch {epoch:2d}/{cfg.epochs_phase2} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Acc: {val_acc:.3f} | F1: {val_f1:.3f} | AUC: {val_auc:.3f} | "
              f"LR: {current_lr:.2e}")

        # Early stopping check
        if current_lr < 1e-7:
            print("    → LR too small, ending Phase 2 early")
            break

    history["phase2_end"] = global_epoch

    # ── Phase 3: Focal gradual increase ───────────────────────────
    print(f"\n{'='*40}")
    print(f"  Phase 3: Focal Gradual Increase ({cfg.epochs_phase3} epochs)")
    print(f"{'='*40}")

    for epoch in range(1, cfg.epochs_phase3 + 1):
        global_epoch += 1
        # Gradually increase gamma to focus on hardest examples
        current_gamma = 2.0 + (epoch / cfg.epochs_phase3) * 1.0  # 2.0 → 3.0
        criterion.gamma = current_gamma

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_prec, val_rec, val_f1, val_auc, _, _ = validate(
            model, val_loader, criterion, device
        )
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_precision"].append(val_prec)
        history["val_recall"].append(val_rec)
        history["val_f1"].append(val_f1)
        history["val_auc"].append(val_auc)
        history["lr"].append(current_lr)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            best_epoch = global_epoch

        print(f"  P3-Epoch {epoch:2d}/{cfg.epochs_phase3} | "
              f"γ={current_gamma:.1f} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Acc: {val_acc:.3f} | F1: {val_f1:.3f} | AUC: {val_auc:.3f}")

    elapsed = time.time() - start_time
    print(f"\n  Training completed in {elapsed/60:.1f} minutes")
    print(f"  Best epoch: {best_epoch} (val loss: {best_val_loss:.4f})")

    # ── Step 7: Save best model & evaluate ────────────────────────
    print("[7/7] Saving best model & evaluating...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(best_model_wts, TRANSFER_MODEL_PATH)
    print(f"    Model saved to: {TRANSFER_MODEL_PATH}")

    # Load best weights
    model.load_state_dict(best_model_wts)

    # Final evaluation
    print(f"\n{'='*60}")
    print(f"  📊 Final Evaluation (Validation Set)")
    print(f"{'='*60}")

    val_loss, val_acc, val_prec, val_rec, val_f1, val_auc, all_labels, all_probs = (
        validate(model, val_loader, criterion, device)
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
    print(f"\n  Confusion Matrix (threshold=0.5):")
    print(f"                  Predicted")
    print(f"                 Neg    Pos")
    print(f"  Actual Neg    {cm[0,0]:4d}  {cm[0,1]:4d}")
    print(f"  Actual Pos    {cm[1,0]:4d}  {cm[1,1]:4d}")
    print(f"\n  Classification Report:")
    print(classification_report(all_labels, preds, target_names=["Non-Fire", "Fire"]))

    # Find optimal threshold
    opt_threshold, opt_metrics = find_optimal_threshold(all_labels, all_probs)
    print(f"\n  Optimal threshold (Youden's J): {opt_threshold:.3f}")
    print(f"    Youden's J: {opt_metrics['J']:.3f}")
    print(f"    TPR (Recall): {opt_metrics['tpr']:.3f}")
    print(f"    FPR: {opt_metrics['fpr']:.3f}")

    # Apply optimal threshold
    preds_opt = (np.array(all_probs) >= opt_threshold).astype(np.int32)
    cm_opt = confusion_matrix(all_labels, preds_opt)
    print(f"\n  Confusion Matrix (threshold={opt_threshold:.3f}):")
    print(f"                  Predicted")
    print(f"                 Neg    Pos")
    print(f"  Actual Neg    {cm_opt[0,0]:4d}  {cm_opt[0,1]:4d}")
    print(f"  Actual Pos    {cm_opt[1,0]:4d}  {cm_opt[1,1]:4d}")

    # Save threshold info
    threshold_info = {
        "optimal_threshold": opt_threshold,
        "metrics_at_optimal": opt_metrics,
        "accuracy_at_05": float(val_acc),
        "f1_at_05": float(val_f1),
        "auc": float(val_auc),
    }
    threshold_path = os.path.join(MODEL_DIR, "best_threshold.json")
    with open(threshold_path, "w") as f:
        json.dump(threshold_info, f, indent=2)
    print(f"\n    Threshold info saved to: {threshold_path}")

    # Plot curves
    plots_dir = os.path.join(PROJECT_ROOT, "training_plots")
    os.makedirs(plots_dir, exist_ok=True)
    plot_curves(history, os.path.join(plots_dir, "transfer_training_curves.png"))
    print(f"    Training curves saved to: {plots_dir}/transfer_training_curves.png")

    print(f"\n  ✅ Done! Model: {TRANSFER_MODEL_PATH}")
    return history


# ═════════════════════════════════════════════════════════════════════
#  CLI
# ═════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FireTransferCNN")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs-phase2", type=int, default=25,
                        help="Override Phase 2 epochs (default: 25)")
    parser.add_argument("--lr-backbone", type=float, default=1e-5,
                        help="Backbone learning rate (default: 1e-5)")
    args = parser.parse_args()
    train(args)
