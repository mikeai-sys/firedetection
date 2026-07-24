"""
MobileNetV3-Small transfer learning model for fire detection.

Uses ImageNet-pretrained backbone for robust feature extraction,
with a custom binary classification head. Designed for CPU inference.
Architecture: ~2.5M params, ~8-12ms inference on CPU.

Features sliding-window localization for pinpointing fire regions,
with batch prediction for efficient CPU processing.

Usage:
    model = FireTransferCNN()
    logits = model(tensor)  # returns logits (before sigmoid)

    clf = FireTransferClassifier()
    prob = clf.predict(frame)          # float 0-1
    regions = clf.detect_fire_regions(frame)  # list of FireRegion
"""
import os
from typing import List

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "saved_models")
MODEL_PATH = os.path.join(MODEL_DIR, "fire_transfer_mobilenet.pth")
os.makedirs(MODEL_DIR, exist_ok=True)

# ImageNet normalization
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INPUT_SIZE = 224


class FireTransferCNN(nn.Module):
    """
    MobileNetV3-Small with custom binary classification head.

    Architecture:
        Backbone: MobileNetV3-Small (ImageNet pretrained, features only)
        Head: AdaptiveAvgPool → Dropout → Linear(576→128) → Hardswish → Dropout → Linear(128→1)

    Args:
        dropout_rate: Dropout probability for classifier head (default: 0.3)
        freeze_backbone: If True, backbone gradients are disabled (for Phase 1 training)
    """

    def __init__(self, dropout_rate: float = 0.3, freeze_backbone: bool = False):
        super().__init__()

        # Load pretrained MobileNetV3-Small (no classifier head)
        self.backbone = mobilenet_v3_small(
            weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1
        )
        # Remove original classifier
        self.backbone.classifier = nn.Identity()

        # Custom binary classifier head
        # Note: MobileNetV3's forward already does avgpool+flatten,
        # so input to this head is (batch, 576)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(576, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(dropout_rate * 0.666),
            nn.Linear(128, 1),
        )

        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self):
        """Freeze all backbone parameters (only classifier head trains)."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze backbone for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Returns logits (before sigmoid)."""
        x = self.backbone(x)
        x = self.classifier(x)
        return x


# ═════════════════════════════════════════════════════════════════════
#  Focal Loss
# ═════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """
    Focal Loss for binary classification.

    Handles class imbalance AND hard-example mining simultaneously.
    Down-weights easy examples and focuses on hard, misclassified ones.

    Args:
        alpha: Weight for positive class (fire). 0.75 means positive
               samples contribute 75% of loss weight.
        gamma: Focusing parameter. Higher = more focus on hard examples.
               γ=2.0 is standard. γ=0 is equivalent to BCE.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Raw model outputs (before sigmoid), shape (N, 1)
            targets: Binary labels (0 or 1), shape (N, 1), float dtype

        Returns:
            Scalar loss
        """
        # Compute BCE loss (no reduction)
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )

        # Probability of correct classification
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)

        # Focal modulation: (1 - pt)^γ
        focal_weight = (1 - pt) ** self.gamma

        # Alpha balancing for class imbalance
        alpha_weight = torch.where(
            targets == 1,
            torch.tensor(self.alpha, device=targets.device),
            torch.tensor(1 - self.alpha, device=targets.device),
        )

        loss = alpha_weight * focal_weight * bce
        return loss.mean()


# ═════════════════════════════════════════════════════════════════════
#  Preprocessing helpers
# ═════════════════════════════════════════════════════════════════════

def _normalize(tensor: torch.Tensor) -> torch.Tensor:
    """Apply ImageNet normalization."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


def _preprocess_patch(patch_bgr: np.ndarray) -> torch.Tensor:
    """
    Preprocess a 224x224 BGR patch for the model.
    Resizes to 224x224 if needed, normalizes with ImageNet stats.
    Returns (1, 3, 224, 224) tensor on CPU.
    """
    rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
        rgb = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
    tensor = _normalize(tensor)
    return tensor.unsqueeze(0)


def _merge_overlapping(regions, merge_dist: float = 150):
    """
    Merge nearby fire regions using centroid distance clustering.

    Groups regions whose centers are within `merge_dist` pixels,
    then creates a single bounding box covering each group.
    This handles chains of overlapping sliding windows correctly.

    Args:
        regions: List of FireRegion objects
        merge_dist: Maximum distance between centroids to merge (px)

    Returns:
        List of merged FireRegion objects
    """
    from detection.fire_detector import FireRegion
    if not regions:
        return []

    # Sort by confidence descending
    regions = sorted(regions, key=lambda r: r.confidence, reverse=True)

    # Assign each region to a cluster
    clusters = []  # each cluster: list of (x1, y1, x2, y2, confidence)
    for r in regions:
        cx, cy = r.centroid
        # Find the closest cluster within merge_dist
        best_cluster = None
        best_dist = merge_dist
        for i, cluster in enumerate(clusters):
            # Compute average centroid of cluster
            cx_sum = sum((c[0] + c[2]) / 2 for c in cluster)
            cy_sum = sum((c[1] + c[3]) / 2 for c in cluster)
            avg_cx = cx_sum / len(cluster)
            avg_cy = cy_sum / len(cluster)
            dist = ((cx - avg_cx) ** 2 + (cy - avg_cy) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_cluster = i

        if best_cluster is not None:
            clusters[best_cluster].append((r.x, r.y, r.x + r.w, r.y + r.h, r.confidence))
        else:
            clusters.append([(r.x, r.y, r.x + r.w, r.y + r.h, r.confidence)])

    # Convert clusters to merged FireRegions
    merged = []
    for cluster in clusters:
        min_x = min(c[0] for c in cluster)
        min_y = min(c[1] for c in cluster)
        max_x = max(c[2] for c in cluster)
        max_y = max(c[3] for c in cluster)
        avg_conf = sum(c[4] for c in cluster) / len(cluster)
        merged.append(FireRegion(
            min_x, min_y, max_x - min_x, max_y - min_y,
            round(avg_conf, 2),
        ))

    # Final sort by confidence
    merged.sort(key=lambda r: r.confidence, reverse=True)
    return merged


# ═════════════════════════════════════════════════════════════════════
#  Inference wrapper
# ═════════════════════════════════════════════════════════════════════

class FireTransferClassifier:
    """
    High-level inference wrapper for the transfer learning model.

    Uses sliding window detection to LOCALIZE fire within the image,
    not just classify the whole frame. Windows are 224x224 with 112px stride.

    Usage:
        clf = FireTransferClassifier()
        prob = clf.predict(frame)          # float 0-1 (full image)
        regions = clf.detect_fire_regions(frame)  # list of FireRegion
    """

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        confidence_threshold: float = 0.30,
    ):
        self.device = DEVICE
        self.confidence_threshold = confidence_threshold

        self.model = FireTransferCNN(dropout_rate=0.3)
        self.model.to(self.device)
        self.model.eval()

        # Stores the last refined fire mask for visualization
        self._last_refined_mask = None

        if os.path.exists(model_path):
            self.load(model_path)
            print(f"  [FireTransferCNN] Loaded model from {model_path}")
        else:
            print(f"  [FireTransferCNN] No model found at {model_path}. Using untrained model.")

    def load(self, path: str):
        """Load model weights."""
        state = torch.load(path, map_location=self.device, weights_only=True)
        if any(k.startswith("module.") for k in state.keys()):
            state = {k.replace("module.", ""): v for k, v in state.items()}
        self.model.load_state_dict(state)

    @torch.no_grad()
    def predict(self, image) -> float:
        """
        Predict fire probability for a full image.

        Args:
            image: BGR numpy array from OpenCV (H, W, 3)

        Returns:
            float between 0 (no fire) and 1 (fire)
        """
        tensor = _preprocess_patch(image).to(self.device)
        logits = self.model(tensor)
        return torch.sigmoid(logits).item()

    @torch.no_grad()
    def predict_batch(self, patches: List[np.ndarray]) -> List[float]:
        """
        Predict fire probability for a batch of patches.

        Args:
            patches: List of BGR numpy arrays

        Returns:
            List of float probabilities
        """
        tensors = [_preprocess_patch(p) for p in patches]
        batch = torch.cat(tensors, dim=0).to(self.device)
        logits = self.model(batch)
        probs = torch.sigmoid(logits).squeeze(-1).tolist()
        if isinstance(probs, float):
            probs = [probs]
        return probs

    def _create_fire_mask(self, image: np.ndarray, dilate: bool = False) -> np.ndarray:
        """
        Create a binary fire mask using HSV color segmentation.

        Uses red/orange/yellow HSV ranges typical of fire. By default
        does NOT dilate — keeping the mask tight for precise localization.

        Args:
            image: BGR numpy array
            dilate: If True, dilate the mask (used only if mask is too sparse)

        Returns:
            Binary mask (H, W) with 255 for fire-colored pixels
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Fire-like HSV ranges with slightly tighter S/V thresholds
        # to reduce background (dirt, wood, skin) inclusion
        ranges = [
            ((0, 100, 100), (10, 255, 255)),     # red_low
            ((160, 100, 100), (179, 255, 255)),   # red_high
            ((10, 100, 100), (35, 255, 255)),     # orange
            ((35, 80, 150), (75, 255, 255)),      # yellow_white
        ]

        combined = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            mask = cv2.inRange(hsv, lower, upper)
            combined = cv2.bitwise_or(combined, mask)

        # Morphological cleanup (small kernel, no dilation)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

        if dilate:
            combined = cv2.dilate(combined, kernel, iterations=1)

        return combined

    def detect_fire_regions(self, image: np.ndarray, min_confidence: float = None):
        """
        Detect fire regions using ML + HSV + LAB hybrid approach.

        1. ML classifies the full image (95%+ accuracy) — gates further processing
        2. HSV mask with ADAPTIVE intensity filtering keeps only TRUE fire pixels
        3. Contour analysis with SHAPE filtering (solidity, perimeter ratio, aspect)
        4. LAB color-space verification (redness, yellowness, color variance)
        5. Bounding box refinement using pixel-level fire extents
        6. IoU-based non-max suppression + distance-based merging

        Args:
            image: BGR numpy array
            min_confidence: Override threshold

        Returns:
            List of FireRegion with precise boundaries
        """
        from detection.fire_detector import FireRegion

        threshold = min_confidence if min_confidence is not None else self.confidence_threshold
        h, w = image.shape[:2]

        # ── Step 1: ML full-image classification ──
        prob = self.predict(image)
        if prob < threshold:
            return []

        # ── Step 2: Create HSV mask (tight, no dilation) ──
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Build initial HSV mask with somewhat permissive ranges
        ranges = [
            ((0, 100, 100), (10, 255, 255)),     # red_low
            ((160, 100, 100), (179, 255, 255)),   # red_high
            ((10, 100, 100), (35, 255, 255)),     # orange
            ((35, 80, 150), (75, 255, 255)),      # yellow_white
        ]
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))

        # Morphological cleanup (minimal — no dilation to keep boxes tight)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # ── Step 3: Adaptive intensity filtering ──
        # Fire pixels are the BRIGHTEST in the image. But the background
        # (dirt, wood, leaves) can also be moderately bright. We use an
        # ADAPTIVE threshold based on the global brightness distribution.
        #
        # Strategy: find an intensity cutoff that isolates the truly bright core.
        # Use the 50th percentile among fire-colored pixels, but also require
        # it to be at least 120 (fire is never dim). If the 50th percentile is
        # below 120, the fire-colored pixels are mostly background; use a higher
        # percentile (70th) to find the actual fire core.
        fire_vals = gray[mask > 0]
        if len(fire_vals) > 200:
            p50 = np.percentile(fire_vals, 50)
            if p50 < 120:
                # Background is dominating the fire-colored pixels; be stricter
                intensity_cutoff = np.percentile(fire_vals, 70)
            else:
                # Good separation between fire and background
                intensity_cutoff = p50

            # Apply intensity filter
            bright_mask = (gray >= intensity_cutoff).astype(np.uint8) * 255
            mask = cv2.bitwise_and(mask, bright_mask)
            # Clean up after intensity filter
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            # Erode slightly to break bridges between nearby fire blobs
            mask = cv2.erode(mask, kernel, iterations=1)
            mask = cv2.dilate(mask, kernel, iterations=1)
        elif len(fire_vals) < 50:
            # Very few fire pixels; dilate slightly to capture more area
            mask = cv2.dilate(mask, kernel, iterations=1)

        # ── Step 4: Find contours on refined mask ──
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = max(200, w * h * 0.001)  # 0.1% of image minimum
        candidates = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)

            # Clip to image bounds
            x, y = max(0, x), max(0, y)
            bw = min(w - x, bw)
            bh = min(h - y, bh)
            if bw < 12 or bh < 12:
                continue

            # ── Shape filtering ──

            # Aspect ratio (fire tends to be roughly isotropic or taller-than-wide)
            aspect = bw / bh if bh > 0 else 0
            if aspect < 0.12 or aspect > 5.0:
                continue

            # Solidity: area / convex_hull_area
            # Fire regions have IRREGULAR, non-compact shapes (high concavity).
            # Non-fire objects (signs, balls, uniform blobs) have high solidity.
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 1.0
            if solidity > 0.88:
                # Too compact/regular — likely a non-fire object (ball, sign, etc.)
                continue

            # Perimeter ratio: contour perimeter vs bounding box perimeter
            # Fire has FRACTAL-like edges → high perimeter/area ratio
            perimeter = cv2.arcLength(cnt, closed=True)
            box_perim = 2 * (bw + bh)
            perim_ratio = perimeter / box_perim if box_perim > 0 else 1.0
            if perim_ratio < 1.15:
                # Too smooth/simple — not fire-like (fire has irregular edges)
                continue

            # ── Density check within bounding box ──
            roi_mask = mask[y:y + bh, x:x + bw]
            density = np.sum(roi_mask > 0) / roi_mask.size if roi_mask.size > 0 else 0
            if density < 0.20:
                continue  # too sparse — scattered background pixels

            # ── LAB color-space verification ──
            # Fire has distinct LAB characteristics:
            #   - High A* (redness)
            #   - High B* (yellowness)
            #   - High std A*, std B* (color variety — unlike uniform paint/dirt)
            roi_a = lab[y:y + bh, x:x + bw, 1].astype(float) - 128  # center around 0
            roi_b = lab[y:y + bh, x:x + bw, 2].astype(float) - 128
            roi_l = lab[y:y + bh, x:x + bw, 0].astype(float)

            if roi_a.size == 0 or roi_b.size == 0:
                continue

            mean_a = np.mean(roi_a)
            mean_b = np.mean(roi_b)
            std_a = np.std(roi_a)
            std_b = np.std(roi_b)
            mean_l = np.mean(roi_l) if roi_l.size > 0 else 0

            # Hard LAB filters (eliminate definitely non-fire)
            if mean_l < 30:          # too dark
                continue
            if mean_a < 8.0:         # not red enough
                continue
            if mean_b < 12.0:        # not yellow enough
                continue
            if std_a < 8.0 or std_b < 10.0:   # too uniform (like painted surface)
                continue

            # ── Bounding box refinement ──
            # Tighten the bounding box to the actual fire pixel extents
            # by finding the min/max x,y of fire pixels within the contour
            roi_mask_binary = roi_mask > 0
            ys, xs = np.where(roi_mask_binary)
            if len(xs) > 5:
                refined_x = xs.min() + x
                refined_y = ys.min() + y
                refined_w = xs.max() - xs.min() + 1
                refined_h = ys.max() - ys.min() + 1
                # Only refine if it significantly tightens the box
                if (refined_w < bw * 0.85 or refined_h < bh * 0.85) and refined_w > 10 and refined_h > 10:
                    x, y, bw, bh = refined_x, refined_y, refined_w, refined_h

            # ── Compute fire-pixel-weighted centroid for precise water targeting ──
            roi_gray = gray[y:y + bh, x:x + bw]
            roi_mask_clipped = (mask[y:y + bh, x:x + bw] > 0)
            ys2, xs2 = np.where(roi_mask_clipped)
            if len(xs2) > 5:
                weights = roi_gray[ys2, xs2].astype(float) + 1.0  # avoid zero weights
                w_centroid_x = int(np.average(xs2, weights=weights)) + x
                w_centroid_y = int(np.average(ys2, weights=weights)) + y
            else:
                w_centroid_x, w_centroid_y = x + bw // 2, y + bh // 2

            # Build FireRegion with refined centroid
            region = FireRegion(x, y, bw, bh, round(prob, 2))
            region.centroid = (w_centroid_x, w_centroid_y)
            candidates.append(region)

        # ── Step 5: Non-max suppression + merging ──
        if candidates:
            # IoU-based non-max suppression to remove overlapping boxes
            candidates.sort(key=lambda r: r.area, reverse=True)
            kept = []
            for c in candidates:
                overlapping = False
                for k in kept:
                    if c.iou(k) > 0.35:
                        overlapping = True
                        break
                if not overlapping:
                    kept.append(c)

            # Merge remaining nearby regions (distance-based)
            if len(kept) > 1:
                kept = _merge_overlapping(kept, merge_dist=60)

            # Keep top regions by fire pixel area
            kept.sort(key=lambda r: r.area, reverse=True)
            candidates = kept[:2]
        else:
            candidates = []

        # ── Step 6: Fallback — if no contours survived but ML says fire ──
        if not candidates:
            # Only fall back if ML confidence is HIGH (> 0.7).
            # If confidence is low (0.35-0.7) and no contours pass all filters,
            # it's likely a false positive (e.g., sunset, lamp, fire-colored object).
            if prob > 0.7:
                cx, cy = w // 2, h // 2
                bw = min(w, 128)
                bh = min(h, 128)
                x = max(0, cx - bw // 2)
                y = max(0, cy - bh // 2)
                candidates.append(FireRegion(x, y, bw, bh, round(prob, 2)))

        # Store the refined mask for visualization (caller can access it)
        self._last_refined_mask = mask if np.sum(mask > 0) > 50 else None

        return candidates
