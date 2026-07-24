"""
Centralized configuration for fire detection model training.
"""
from dataclasses import dataclass, field
import os


@dataclass
class TrainingConfig:
    # Model
    model_type: str = "mobilenet_v3_small"  # or "compact_cnn"
    input_size: int = 224
    dropout_rate: float = 0.3

    # Training
    batch_size: int = 16
    epochs_phase1: int = 5   # frozen backbone
    epochs_phase2: int = 25  # full fine-tune
    epochs_phase3: int = 5   # focal gradual
    lr_head: float = 1e-3
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-4

    # Loss
    loss_type: str = "focal"  # "focal" or "bce_weighted"
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0

    # Data
    dataset_path: str = "/home/user/Downloads/archive/Fire-Detection"
    val_ratio: float = 0.2
    num_workers: int = 2

    # Output
    model_save_dir: str = "saved_models"
    model_save_name: str = "fire_transfer_mobilenet.pth"

    @property
    def model_save_path(self):
        return os.path.join(self.model_save_dir, self.model_save_name)

    # Augmentation
    aug_scale_min: float = 0.6        # RandomResizedCrop scale
    aug_rotation: float = 25          # degrees
    aug_brightness: float = 0.3
    aug_contrast: float = 0.3
    aug_saturation: float = 0.3
    aug_hue: float = 0.1
    aug_perspective: float = 0.15
    aug_blur_kernel: int = 3

    # Inference
    default_threshold: float = 0.30
    min_threshold: float = 0.05
    max_threshold: float = 0.80
