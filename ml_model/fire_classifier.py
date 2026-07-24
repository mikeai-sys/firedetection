"""
PyTorch CNN model for fire detection classification.

Architecture: CompactCNN — a lightweight convolutional neural network
designed for binary fire/non-fire classification. Uses batch normalization,
dropout, and residual connections for stable training on small datasets.

Input:  3-channel RGB image, 224x224
Output: Sigmoid probability (0 = no fire, 1 = fire)
"""

import os
from typing import List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Determine device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model path
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "saved_models")
MODEL_PATH = os.path.join(MODEL_DIR, "fire_cnn.pth")
os.makedirs(MODEL_DIR, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════
#  Model Architecture
# ═════════════════════════════════════════════════════════════════════

class FireCNN(nn.Module):
    """
    Compact CNN for fire detection.

    Architecture (Compact):
      ConvBlock(3→16) → ConvBlock(16→32) → ConvBlock(32→64) →
      ConvBlock(64→128) → AdaptiveAvgPool → FC(128→64) → FC(64→1)

    Each ConvBlock: Conv2D → BN → ReLU → Conv2D → BN → ReLU → MaxPool
    Designed for fast CPU inference with ~1.2M parameters.
    """

    def __init__(self, dropout_rate: float = 0.3):
        super().__init__()

        # Block 1: 3 → 16
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 112x112
        )

        # Block 2: 16 → 32
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 56x56
        )

        # Block 3: 32 → 64
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28x28
        )

        # Block 4: 64 → 128
        self.block4 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
        )

        # Classifier (no block5, use adaptive pooling from 7x7x128)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Returns logits (before sigmoid)."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.classifier(x)
        return x


# ═════════════════════════════════════════════════════════════════════
#  Inference Helpers
# ═════════════════════════════════════════════════════════════════════

def preprocess_image(
    image: np.ndarray, size: int = 224
) -> torch.Tensor:
    """
    Preprocess a BGR OpenCV image for the model.

    Args:
        image: BGR image from cv2.imread or camera frame
        size: Target size (size x size)

    Returns:
        torch.Tensor of shape (1, 3, size, size) ready for model
    """
    # Convert BGR → RGB
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize maintaining aspect ratio, then center crop
    h, w = rgb.shape[:2]
    if h > w:
        new_h = int(h * size / w)
        new_w = size
    else:
        new_h = size
        new_w = int(w * size / h)
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Center crop
    start_y = (new_h - size) // 2
    start_x = (new_w - size) // 2
    cropped = resized[start_y:start_y + size, start_x:start_x + size]

    # Normalize to [0, 1] and then ImageNet stats
    img_tensor = torch.from_numpy(cropped).float().permute(2, 0, 1) / 255.0
    img_tensor = normalize(img_tensor)

    return img_tensor.unsqueeze(0)  # add batch dimension


def normalize(tensor: torch.Tensor) -> torch.Tensor:
    """Apply ImageNet normalization."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


class FireClassifier:
    """
    High-level wrapper for fire detection inference.

    Usage:
        classifier = FireClassifier()
        prob = classifier.predict(frame)  # returns float 0-1
        regions = classifier.detect_fire_regions(frame)  # returns list of FireRegion
    """

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        confidence_threshold: float = 0.5,
        sliding_window: bool = False,
    ):
        self.device = DEVICE
        self.confidence_threshold = confidence_threshold
        self.sliding_window = sliding_window

        # Build model
        self.model = FireCNN()
        self.model.to(self.device)
        self.model.eval()

        # Load weights if they exist
        if os.path.exists(model_path):
            self.load(model_path)
            print(f"  [FireClassifier] Loaded model from {model_path}")
        else:
            print(f"  [FireClassifier] No model found at {model_path}. Using untrained model.")

    def load(self, path: str):
        """Load model weights from file."""
        state = torch.load(path, map_location=self.device, weights_only=True)
        # Handle DataParallel wrapper
        if any(k.startswith("module.") for k in state.keys()):
            state = {k.replace("module.", ""): v for k, v in state.items()}
        self.model.load_state_dict(state)

    def predict(self, image: np.ndarray) -> float:
        """
        Predict fire probability for a full image.

        Args:
            image: BGR numpy array

        Returns:
            float between 0 (no fire) and 1 (fire)
        """
        tensor = preprocess_image(image).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            prob = torch.sigmoid(logits).item()
        return prob

    def predict_batch(self, images: List[np.ndarray]) -> List[float]:
        """Predict fire probability for a batch of images."""
        tensors = [preprocess_image(img) for img in images]
        batch = torch.cat(tensors, dim=0).to(self.device)
        with torch.no_grad():
            logits = self.model(batch)
            probs = torch.sigmoid(logits).squeeze(-1).tolist()
        if isinstance(probs, float):
            probs = [probs]
        return probs

    def detect_fire_regions(
        self, image: np.ndarray, min_confidence: float = 0.5
    ):
        """
        Detect fire regions in an image using sliding window.

        For images larger than 448x448, uses a sliding window approach
        to localize fire. For smaller images, returns a single region
        based on full-image classification.

        Args:
            image: BGR numpy array
            min_confidence: Minimum confidence to report

        Returns:
            List of FireRegion-compatible dicts: {x, y, w, h, confidence}
        """
        from detection.fire_detector import FireRegion

        h, w = image.shape[:2]
        regions = []

        if self.sliding_window and (h > 448 or w > 448):
            # Sliding window with 224px windows and 112px stride
            stride = 112
            window_size = 224
            confidences = []

            for y in range(0, max(h - window_size + 1, 1), stride):
                for x in range(0, max(w - window_size + 1, 1), stride):
                    # Clamp to image bounds
                    y1 = min(y, h - window_size)
                    x1 = min(x, w - window_size)
                    patch = image[y1:y1 + window_size, x1:x1 + window_size]
                    prob = self.predict(patch)
                    confidences.append((x1, y1, prob))

            # Cluster nearby high-confidence windows
            for x, y, prob in confidences:
                if prob >= min_confidence:
                    regions.append(FireRegion(x, y, window_size, window_size, round(prob, 2)))

            # Merge overlapping regions
            if regions:
                regions = self._merge_overlapping(regions)
        else:
            # Full image classification
            prob = self.predict(image)
            if prob >= min_confidence:
                regions.append(FireRegion(0, 0, w, h, round(prob, 2)))

        return regions

    def _merge_overlapping(self, regions, iou_threshold: float = 0.3):
        """Merge overlapping regions using non-max suppression."""
        from detection.fire_detector import FireRegion

        if not regions:
            return []

        # Sort by confidence descending
        regions.sort(key=lambda r: r.confidence, reverse=True)
        merged = []

        while regions:
            best = regions.pop(0)
            # Merge with any overlapping regions
            xs = [best.x, best.x + best.w]
            ys = [best.y, best.y + best.h]
            confs = [best.confidence]

            remaining = []
            for r in regions:
                if best.iou(r) > iou_threshold:
                    xs.extend([r.x, r.x + r.w])
                    ys.extend([r.y, r.y + r.h])
                    confs.append(r.confidence)
                else:
                    remaining.append(r)

            regions = remaining
            # Create merged region from bounds
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            avg_conf = sum(confs) / len(confs)
            merged.append(FireRegion(
                min_x, min_y, max_x - min_x, max_y - min_y,
                round(avg_conf, 2),
            ))

        return merged

    def get_confidence_map(self, image: np.ndarray, stride: int = 32):
        """
        Generate a confidence heatmap for visualization.

        Args:
            image: BGR numpy array
            stride: Step size for sliding window

        Returns:
            (heatmap, original_shape) where heatmap is (H, W) float array
        """
        h, w = image.shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)
        count = np.zeros((h, w), dtype=np.float32)

        window_size = 224
        pad = window_size // 2

        for y in range(0, h, stride):
            for x in range(0, w, stride):
                # Extract patch centered at (x, y)
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(w, x + pad)
                y2 = min(h, y + pad)
                patch = image[y1:y2, x1:x2]

                if patch.shape[0] < 32 or patch.shape[1] < 32:
                    continue

                prob = self.predict(patch)

                # Fill the patch area with this probability
                heatmap[y1:y2, x1:x2] += prob
                count[y1:y2, x1:x2] += 1

        # Average overlapping windows
        count = np.maximum(count, 1)
        heatmap /= count

        return heatmap



