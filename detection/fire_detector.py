"""
Fire Detection Engine using HSV + LAB color segmentation with OpenCV and NumPy.

Detects fire regions by analyzing color characteristics of flames
(red, orange, yellow) using HSV color masking, with additional LAB
color-space verification to reduce false positives (e.g., sunlit dirt).

Includes:
  - Multi-color-space validation (HSV + LAB)
  - Temporal consistency tracking across frames
  - Pillow-based text rendering for clean Unicode/emoji support
  - Smart label positioning to avoid overlap between adjacent boxes
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from collections import OrderedDict

# ── Pillow for Unicode text rendering ──────────────────────────────────
try:
    from PIL import Image, ImageDraw, ImageFont
    _PILLOW_AVAILABLE = True
except ImportError:
    _PILLOW_AVAILABLE = False


def _get_font(size: int = 16):
    """Load a suitable Unicode-capable font, falling back to PIL default."""
    if not _PILLOW_AVAILABLE:
        return None

    # Try common emoji-capable fonts
    font_paths = [
        "/usr/share/fonts/truetype/noto/NotoEmoji-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    ]
    for path in font_paths:
        try:
            return ImageFont.truetype(path, size)
        except (IOError, OSError):
            continue
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except (IOError, OSError):
        pass
    return ImageFont.load_default()


# ── Data structures ────────────────────────────────────────────────────

@dataclass
class FireRegion:
    """Represents a detected fire region in the frame."""
    x: int
    y: int
    w: int
    h: int
    confidence: float
    centroid: Tuple[int, int] = (0, 0)

    def __post_init__(self):
        self.centroid = (self.x + self.w // 2, self.y + self.h // 2)

    @property
    def area(self) -> int:
        return self.w * self.h

    def iou(self, other: 'FireRegion') -> float:
        """Intersection-over-Union with another FireRegion."""
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x + self.w, other.x + other.w)
        y2 = min(self.y + self.h, other.y + other.h)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


@dataclass
class TrackedRegion:
    """
    A fire region tracked across multiple frames for temporal consistency.
    Uses a state machine: NEW → CONFIRMING → CONFIRMED
    """
    NEW = "new"
    CONFIRMING = "confirming"
    CONFIRMED = "confirmed"
    DYING = "dying"

    region: FireRegion
    state: str = NEW
    consecutive_frames: int = 1
    lost_frames: int = 0
    smoothed_confidence: float = 0.0

    def update(self, region: FireRegion):
        """Update with a matching region from a new frame."""
        self.region = region
        self.consecutive_frames += 1
        self.lost_frames = 0
        # Exponential moving average for stable confidence
        self.smoothed_confidence = 0.7 * self.smoothed_confidence + 0.3 * region.confidence
        if self.consecutive_frames >= 2 and self.state == self.NEW:
            self.state = self.CONFIRMING
        if self.consecutive_frames >= 4 and self.state == self.CONFIRMING:
            self.state = self.CONFIRMED

    def miss(self):
        """Called when no matching region in the current frame."""
        self.lost_frames += 1
        if self.lost_frames >= 2:
            self.state = self.DYING

    @property
    def is_alive(self) -> bool:
        return self.state != self.DYING

    @property
    def should_report(self) -> bool:
        """Whether this region should be reported as a fire."""
        return self.state in (self.CONFIRMING, self.CONFIRMED)


@dataclass
class DetectionConfig:
    """Configuration parameters for fire detection tuning."""
    # HSV range definitions
    hsv_ranges: List[Tuple[Tuple[int, int, int], Tuple[int, int, int], str]] = field(
        default_factory=lambda: [
            ((0, 100, 100), (10, 255, 255), "red_low"),
            ((160, 100, 100), (179, 255, 255), "red_high"),
            ((10, 100, 100), (35, 255, 255), "orange"),
            ((35, 80, 150), (75, 255, 255), "yellow_white"),
        ]
    )
    # LAB constraints for fire verification (approximate)
    # Fire pixels in LAB: high A (red), moderate B (yellow)
    lab_a_min: float = 8.0    # minimum mean A* for fire
    lab_b_min: float = 12.0   # minimum mean B* for fire
    lab_a_std_min: float = 8.0   # fire has varied A (not uniform like dirt)
    lab_b_std_min: float = 10.0  # fire has varied B

    min_area: int = 200
    min_variance: float = 15.0
    aspect_min: float = 0.2
    aspect_max: float = 5.0
    morph_kernel_size: int = 5
    dilate_iterations: int = 1
    sensitivity: float = 0.5  # 0.0 (strict) to 1.0 (permissive)

    # Temporal consistency
    temporal_min_frames: int = 3       # frames before reporting fire
    temporal_iou_threshold: float = 0.25  # IoU to match same region

    # Confidence weighting
    conf_area_weight: float = 0.20
    conf_variance_weight: float = 0.35
    conf_density_weight: float = 0.25
    conf_lab_weight: float = 0.20


class FireDetector:
    """
    Detects fire in video frames using HSV + LAB color segmentation.

    The detector:
    1. Applies multiple HSV color masks tuned for fire-like colors
    2. Validates candidates using LAB color-space checks
    3. Filters by area, aspect ratio, color variance, and density
    4. Tracks regions across frames for temporal consistency
    5. Renders clean Unicode text using Pillow
    """

    def __init__(self, config: DetectionConfig = None):
        self.config = config or DetectionConfig()
        self._prev_regions: List[FireRegion] = []
        self._tracked: List[TrackedRegion] = []
        self._frame_count = 0
        self._last_label_positions: List[Tuple[int, int, int, int]] = []  # (x, y, w, h)

    # ── Public API ─────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> List[FireRegion]:
        """
        Process a single BGR frame and return confirmed fire regions.

        Args:
            frame: BGR image as numpy array

        Returns:
            List of FireRegion objects passing all filters
        """
        self._frame_count += 1
        if frame is None or frame.size == 0:
            return []

        height, width = frame.shape[:2]
        if height == 0 or width == 0:
            return []

        # 1. Convert color spaces
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

        # 2. Create HSV color mask for fire
        combined_mask = self._create_color_mask(hsv)

        # 3. Morphological cleanup
        cleaned_mask = self._morphological_cleanup(combined_mask)

        # 4. Find candidate regions from HSV mask
        hsv_regions = self._find_fire_regions(cleaned_mask, hsv, lab)

        # 5. Apply LAB verification to reduce false positives
        lab_verified = self._verify_lab(hsv_regions, lab)

        # 6. Apply temporal consistency filter
        confirmed = self._apply_temporal_filter(lab_verified)

        # Update tracked label positions for overlap avoidance
        self._last_label_positions = [
            (r.x, r.y, r.w, r.h) for r in confirmed
        ]

        return confirmed

    # ── HSV Masking ────────────────────────────────────────────────────

    def _create_color_mask(self, hsv: np.ndarray) -> np.ndarray:
        """Create a binary mask combining all fire-like HSV ranges."""
        sensitivity = self.config.sensitivity
        combined = np.zeros(hsv.shape[:2], dtype=np.uint8)

        for lower, upper, label in self.config.hsv_ranges:
            # Adjust lower bounds based on sensitivity
            if "red" in label:
                s_min = max(30, int(100 * (1.3 - sensitivity * 0.6)))
                v_min = max(30, int(100 * (1.3 - sensitivity * 0.6)))
            else:
                s_min = max(50, int(100 * (1.5 - sensitivity * 0.8)))
                v_min = max(50, int(100 * (1.5 - sensitivity * 0.8)))

            adj_lower = (lower[0], s_min, v_min)
            mask = cv2.inRange(hsv, adj_lower, upper)
            combined = cv2.bitwise_or(combined, mask)

        return combined

    def _morphological_cleanup(self, mask: np.ndarray) -> np.ndarray:
        """Apply morphological operations to clean up the mask."""
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.morph_kernel_size, self.config.morph_kernel_size),
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, kernel, iterations=self.config.dilate_iterations)
        return mask

    # ── Region Finding ─────────────────────────────────────────────────

    def _find_fire_regions(
        self, mask: np.ndarray, hsv: np.ndarray, lab: np.ndarray
    ) -> List[FireRegion]:
        """Find contours in mask and return validated fire candidates."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        fire_regions = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.config.min_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)

            # Aspect ratio check
            aspect = w / h if h > 0 else 0
            if aspect < self.config.aspect_min or aspect > self.config.aspect_max:
                continue

            # Clip to image bounds
            h_img, w_img = hsv.shape[:2]
            x, y = max(0, x), max(0, y)
            w = min(w_img - x, w)
            h = min(h_img - y, h)
            if w <= 0 or h <= 0:
                continue

            # Variance check in Value channel (fire has high variance)
            roi_v = hsv[y: y + h, x: x + w, 2]
            if roi_v.size > 0:
                variance = np.var(roi_v)
                if variance < self.config.min_variance:
                    continue

            # Density check
            roi_mask = mask[y: y + h, x: x + w]
            density = np.sum(roi_mask > 0) / roi_mask.size if roi_mask.size > 0 else 0
            if density < 0.12:
                continue

            # Compute fire-specific metrics
            # 1. Saturation spread (fire has varied saturation)
            roi_s = hsv[y: y + h, x: x + w, 1]
            sat_spread = np.std(roi_s) if roi_s.size > 0 else 0

            # 2. Hue spread (fire has varied hues from yellow to red)
            roi_h = hsv[y: y + h, x: x + w, 0].astype(float)
            # Handle hue wrap-around
            hue_spread = np.std(roi_h) if roi_h.size > 0 else 0

            # 3. LAB-based metrics
            roi_l = lab[y: y + h, x: x + w, 0]
            roi_a = lab[y: y + h, x: x + w, 1].astype(float) - 128  # center around 0
            roi_b = lab[y: y + h, x: x + w, 2].astype(float) - 128

            mean_a = np.mean(roi_a) if roi_a.size > 0 else 0
            mean_b = np.mean(roi_b) if roi_b.size > 0 else 0
            mean_l = np.mean(roi_l) if roi_l.size > 0 else 0

            # Compute confidence
            confidence = self._compute_confidence(
                area=area,
                variance=variance,
                density=density,
                mean_a=mean_a,
                mean_b=mean_b,
                sat_spread=sat_spread,
                hue_spread=hue_spread,
            )

            region = FireRegion(x, y, w, h, confidence)
            fire_regions.append(region)

        # Sort by confidence descending
        fire_regions.sort(key=lambda r: r.confidence, reverse=True)
        return fire_regions

    # ── LAB Verification ───────────────────────────────────────────────

    def _verify_lab(
        self, regions: List[FireRegion], lab: np.ndarray
    ) -> List[FireRegion]:
        """
        Verify regions using LAB color space with distribution analysis.

        Uses a soft approach: computes a lab_quality score (0-1) that
        penalizes non-fire-like characteristics. Regions with very low
        quality are filtered out; others have their confidence adjusted.

        Fire characteristics in LAB:
          - Mean A* > threshold (redness)
          - Mean B* > threshold (yellowness)
          - High std in A* and B* (varied, dynamic color)
          - High B/A ratio (yellow-orange, not pure red)
          - High color diversity (not uniform like paint)
        """
        cfg = self.config
        s = cfg.sensitivity
        verified = []

        # Sensitivity-adjusted thresholds: lower sensitivity = stricter
        a_threshold = cfg.lab_a_min * (1.2 + (1.0 - s) * 1.5)
        b_threshold = cfg.lab_b_min * (1.2 + (1.0 - s) * 1.5)

        for region in regions:
            x, y, w, h = region.x, region.y, region.w, region.h
            roi_a = lab[y: y + h, x: x + w, 1].astype(float) - 128
            roi_b = lab[y: y + h, x: x + w, 2].astype(float) - 128
            roi_l = lab[y: y + h, x: x + w, 0].astype(float)

            if roi_a.size == 0 or roi_b.size == 0:
                continue

            mean_a = np.mean(roi_a)
            mean_b = np.mean(roi_b)
            std_a = np.std(roi_a)
            std_b = np.std(roi_b)
            mean_l = np.mean(roi_l) if roi_l.size > 0 else 0
            std_l = np.std(roi_l) if roi_l.size > 0 else 0

            # ── Hard filters (eliminate definitely non-fire) ──
            # Too dark
            if mean_l < 30:
                continue
            # Not red/yellow enough
            if mean_a < a_threshold or mean_b < b_threshold:
                continue

            # ── Compute LAB quality score (0-1) ──
            quality = 1.0

            # Color spread score: fire has varied A and B channels
            spread_score = min(
                (std_a / 25.0) * 0.5 + (std_b / 30.0) * 0.5,
                1.0,
            )
            quality *= max(spread_score, 0.1)

            # Brightness spread: fire mixes bright and dark
            if std_l > 0:
                l_spread = min(std_l / 50.0, 1.0)
                quality *= max(l_spread, 0.1)

            # B/A ratio: fire has B ≈ A or B > A (yellowish)
            if mean_a > 0:
                ba_ratio = mean_b / mean_a
                # Score peaks around ba_ratio = 1.5, drops for very low or very high
                ba_score = min(ba_ratio / 1.5, 1.5 / ba_ratio) if ba_ratio > 0 else 0
                quality *= max(ba_score, 0.1)

            # Color diversity: fire has many unique (A,B) pairs
            if roi_a.size > 0:
                a_bins = np.digitize(roi_a.flatten(), bins=np.arange(-128, 129, 16))
                b_bins = np.digitize(roi_b.flatten(), bins=np.arange(-128, 129, 16))
                pairs = np.column_stack((a_bins, b_bins))
                unique_pairs = len(np.unique(pairs, axis=0))
                total_pixels = pairs.shape[0]
                diversity = unique_pairs / max(total_pixels, 1) * 10000
                # diversity: fire ~0.7-3.0, uniform objects ~0.5
                div_score = min(diversity / 1.0, 1.0)
                quality *= max(div_score, 0.1)

            # Apply quality penalty to region confidence
            region.confidence = round(region.confidence * quality, 2)

            # Only keep if confidence remains meaningful
            if region.confidence >= 0.15:
                verified.append(region)

        return verified

    # ── Confidence Scoring ─────────────────────────────────────────────

    def _compute_confidence(
        self,
        area: float,
        variance: float,
        density: float,
        mean_a: float,
        mean_b: float,
        sat_spread: float,
        hue_spread: float,
    ) -> float:
        """Multi-factor confidence score for a fire region."""
        # Normalize each metric to [0, 1]
        area_score = min(area / 5000.0, 1.0)
        variance_score = min(variance / 100.0, 1.0)
        density_score = min(density / 0.5, 1.0) * 0.5 + 0.5

        # LAB scores: fire has high A and B
        a_score = min(max(mean_a / 30.0, 0.0), 1.0)
        b_score = min(max(mean_b / 40.0, 0.0), 1.0)
        lab_score = 0.5 * a_score + 0.5 * b_score

        cfg = self.config
        confidence = (
            cfg.conf_area_weight * area_score
            + cfg.conf_variance_weight * variance_score
            + cfg.conf_density_weight * density_score
            + cfg.conf_lab_weight * lab_score
        )

        # Bonus for high saturation spread (fire has varied, dynamic color)
        sat_bonus = min(sat_spread / 60.0, 0.2)
        confidence += sat_bonus * 0.5

        return round(min(max(confidence, 0.0), 1.0), 2)

    # ── Temporal Consistency ──────────────────────────────────────────

    def _apply_temporal_filter(self, regions: List[FireRegion]) -> List[FireRegion]:
        """
        Track regions across frames using IoU matching.
        Only reports regions confirmed across multiple frames.
        """
        matched_current = set()

        # Match current regions to existing tracks
        for region in regions:
            best_match = None
            best_iou = self.config.temporal_iou_threshold

            for track in self._tracked:
                if not track.is_alive:
                    continue
                iou = region.iou(track.region)
                if iou > best_iou:
                    best_iou = iou
                    best_match = track

            if best_match is not None:
                best_match.update(region)
                matched_current.add(id(best_match))
            else:
                # Start a new track
                new_track = TrackedRegion(region)
                new_track.smoothed_confidence = region.confidence
                self._tracked.append(new_track)
                matched_current.add(id(new_track))

        # Mark unmatched tracks as missing
        for track in self._tracked:
            if id(track) not in matched_current:
                track.miss()

        # Remove dead tracks
        self._tracked = [t for t in self._tracked if t.is_alive]

        # Limit tracked regions
        if len(self._tracked) > 20:
            self._tracked = self._tracked[-20:]

        # Return only confirmed regions
        confirmed = []
        for track in self._tracked:
            if track.should_report:
                # Use smoothed confidence
                region = track.region
                region.confidence = round(track.smoothed_confidence, 2)
                confirmed.append(region)

        return confirmed

    # ── Drawing (Pillow-based for Unicode) ────────────────────────────

    def draw_detections(self, frame: np.ndarray, regions: List[FireRegion]) -> np.ndarray:
        """
        Draw bounding boxes and labels for detected fire regions.

        Uses Pillow for clean Unicode/emoji text rendering.
        Dynamically positions labels to avoid overlap between adjacent boxes.
        """
        result = frame.copy()

        # Collect label regions to avoid overlap
        placed_labels: List[Tuple[int, int, int, int]] = []

        for i, region in enumerate(regions):
            intensity = int(255 * region.confidence)
            color = (0, 0, intensity)  # BGR red

            # ── Bounding box ──
            cv2.rectangle(
                result,
                (region.x, region.y),
                (region.x + region.w, region.y + region.h),
                color,
                2,
            )

            # ── Semi-transparent fill ──
            overlay = result.copy()
            cv2.rectangle(
                overlay,
                (region.x, region.y),
                (region.x + region.w, region.y + region.h),
                (0, 0, intensity),
                -1,
            )
            cv2.addWeighted(overlay, 0.12, result, 0.88, 0, result)

            # ── Confidence bar on the left edge ──
            bar_height = int(region.h * region.confidence)
            bar_x = region.x - 6
            if bar_x >= 0:
                cv2.rectangle(
                    result,
                    (bar_x, region.y + region.h - bar_height),
                    (bar_x + 3, region.y + region.h),
                    (0, int(255 * region.confidence), 255 - intensity),
                    -1,
                )

            # ── Label with confidence ──
            label = f"FIRE {region.confidence:.0%}"
            label_coords = self._find_label_position(
                region, placed_labels, frame.shape[:2]
            )
            placed_labels.append(label_coords)

            label_x, label_y, label_w, label_h = label_coords

            # Draw label background
            cv2.rectangle(
                result,
                (label_x - 4, label_y - label_h),
                (label_x + label_w + 4, label_y + 4),
                (0, 0, 0),
                -1,
            )

            # Draw label border (confidence-colored)
            cv2.rectangle(
                result,
                (label_x - 4, label_y - label_h),
                (label_x + label_w + 4, label_y + 4),
                (0, 0, intensity),
                1,
            )

            # Render text using Pillow for clean Unicode
            self._draw_label_text(
                result, label, (label_x, label_y - label_h + 4),
                color=(0, 0, 255),
                font_size=14,
            )

        return result

    def _find_label_position(
        self,
        region: FireRegion,
        placed: List[Tuple[int, int, int, int]],
        frame_shape: Tuple[int, int],
    ) -> Tuple[int, int, int, int]:
        """
        Find a non-overlapping position for the label.
        Tries: above box, below box, left of box, right of box.
        Returns (x, y, width, height) of the label rectangle.
        """
        label_size = self._estimate_label_size(f"FIRE {region.confidence:.0%}")
        lw, lh = label_size
        margin = 30  # minimum gap between labels

        # Candidate positions, in priority order
        candidates = []

        # Above the box
        candidates.append((region.x, region.y - 8, lw, lh))

        # Below the box
        candidates.append((region.x, region.y + region.h + lh + 8, lw, lh))

        # To the left (centered vertically)
        candidates.append((max(0, region.x - lw - 10), region.y + region.h // 2 - lh // 2, lw, lh))

        # To the right
        candidates.append(
            (region.x + region.w + 10, region.y + region.h // 2 - lh // 2, lw, lh)
        )

        # Inside the box (top)
        candidates.append((region.x + 4, region.y + 4, lw, lh))

        # Pick first candidate that doesn't overlap with placed labels
        for cx, cy, cw, ch in candidates:
            # Check frame bounds
            if cx < 0 or cy - ch < 0:
                continue
            h, w = frame_shape
            if cx + cw > w:
                continue

            # Check overlap with already-placed labels
            overlapping = False
            for px, py, pw, ph in placed:
                # Check if rectangles overlap (with margin)
                if not (
                    cx + cw + margin < px
                    or cx > px + pw + margin
                    or cy + margin < py - ph
                    or cy - ch > py + margin
                ):
                    overlapping = True
                    break

            if not overlapping:
                return (cx, cy, cw, ch)

        # Fallback: original position above box with offset based on index
        offset = len(placed) * (lh + 6)
        return (region.x, region.y - 8 - offset, lw, lh)

    def _estimate_label_size(self, text: str, font_size: int = 14) -> Tuple[int, int]:
        """Estimate label dimensions for layout calculation."""
        if _PILLOW_AVAILABLE:
            font = _get_font(font_size)
            if font:
                # Use getbbox for more accurate measurement
                bbox = font.getbbox(text)
                return (bbox[2] - bbox[0] + 10, bbox[3] - bbox[1] + 6)

        # Fallback: use OpenCV estimation
        (tw, th), _ = cv2.getTextSize(
            text.replace("FIRE", "FIRE"),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            2,
        )
        return (tw + 16, th + 10)

    def _draw_label_text(
        self,
        frame: np.ndarray,
        text: str,
        position: Tuple[int, int],
        color: Tuple[int, int, int] = (0, 0, 255),
        font_size: int = 14,
    ):
        """Draw text on frame using Pillow (Unicode-safe) with OpenCV fallback."""
        x, y = position

        if _PILLOW_AVAILABLE:
            try:
                # Convert BGR OpenCV frame to RGB PIL image
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                draw = ImageDraw.Draw(pil_img)
                font = _get_font(font_size)

                if font is not None:
                    # Render text
                    bgr_color = (color[2], color[1], color[0])  # BGR -> RGB for PIL
                    draw.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0))  # shadow
                    draw.text((x, y), text, font=font, fill=bgr_color)  # main

                    # Convert back to BGR OpenCV
                    frame[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                    return
            except Exception:
                pass  # Fall through to OpenCV fallback

        # OpenCV fallback (no emoji, but text will render)
        cv2.putText(
            frame,
            text.replace("FIRE", "FIRE"),  # Remove emoji if present
            (x, y + font_size),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

    def draw_status_hud(
        self,
        frame: np.ndarray,
        regions: List[FireRegion],
        fps: float = 0.0,
        source: str = "",
    ) -> np.ndarray:
        """Draw status information overlay using Pillow for clean Unicode."""
        result = frame.copy()
        h, w = result.shape[:2]

        # ── Semi-transparent top bar ──
        overlay = result.copy()
        cv2.rectangle(overlay, (0, 0), (w, 44), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, result, 0.45, 0, result)

        # ── Status text ──
        if regions:
            status = "FIRE DETECTED"
            status_color = (0, 0, 255)
            max_conf = max(r.confidence for r in regions)
            detail = f"  {len(regions)} region(s)  |  max {max_conf:.0%}"
        else:
            status = "No Fire Detected"
            status_color = (0, 255, 0)
            detail = ""

        # Draw using Pillow
        self._draw_label_text(
            result, status + detail, (12, 10),
            color=status_color, font_size=16,
        )

        # ── Right side info ──
        info_parts = []
        info_parts.append(f"FPS: {fps:.1f}")
        info_parts.append(f"Regions: {len(regions)}")
        if source:
            info_parts.append(f"{source}")

        info_text = "  |  ".join(info_parts)
        info_x = w - self._estimate_label_size(info_text, 13)[0] - 16

        self._draw_label_text(
            result, info_text, (info_x, 12),
            color=(200, 200, 200), font_size=13,
        )

        # ── Fire icon / alert bar on left edge ──
        if regions:
            # Red alert bar on the left edge
            cv2.rectangle(result, (0, 44), (4, h), (0, 0, 255), -1)

            # Bottom-left: per-region summary
            y_offset = h - 20 * len(regions) - 10
            for i, region in enumerate(regions):
                summary = f"#{i + 1}: ({region.x}, {region.y})  {region.w}x{region.h}  {region.confidence:.0%}"
                self._draw_label_text(
                    result, summary, (10, y_offset + 20 * i),
                    color=(0, 0, 200), font_size=12,
                )

        return result

    # ── Utilities ──────────────────────────────────────────────────────

    def get_fire_mask(self, frame: np.ndarray) -> np.ndarray:
        """Get just the binary fire mask for debugging."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = self._create_color_mask(hsv)
        mask = self._morphological_cleanup(mask)
        return mask

    def reset_tracking(self):
        """Reset temporal tracking state (call when switching sources)."""
        self._tracked.clear()
        self._prev_regions.clear()
        self._frame_count = 0
        self._last_label_positions.clear()
