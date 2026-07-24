"""
Water Splash Effect Engine using a particle system.

When fire is detected, this module creates an animated water spray effect
that appears to extinguish the fire. Uses a physics-based particle system
with gravity, drag, and alpha fading for realistic-looking water.
"""

import math
import random
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

from detection.fire_detector import FireRegion

# ── Pillow for clean text ──────────────────────────────────────────────
try:
    from PIL import Image, ImageDraw, ImageFont
    _PILLOW_AVAILABLE = True
except ImportError:
    _PILLOW_AVAILABLE = False


def _get_font(size: int = 14):
    """Load a Unicode-capable font, falling back to PIL default."""
    if not _PILLOW_AVAILABLE:
        return None
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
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


def _draw_pil_text(
    frame: np.ndarray,
    text: str,
    position: Tuple[int, int],
    color: Tuple[int, int, int] = (200, 200, 200),
    font_size: int = 14,
):
    """Draw Unicode-safe text using Pillow, with OpenCV fallback."""
    x, y = position
    if _PILLOW_AVAILABLE:
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(pil_img)
            font = _get_font(font_size)
            if font:
                bgr_color = (color[2], color[1], color[0])
                draw.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0))
                draw.text((x, y), text, font=font, fill=bgr_color)
                frame[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                return
        except Exception:
            pass
    # Fallback
    cv2.putText(
        frame, text, (x, y + font_size),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
    )


# ── Data structures ────────────────────────────────────────────────────

@dataclass
class Particle:
    """A single water droplet particle."""
    x: float
    y: float
    vx: float
    vy: float
    lifetime: float
    max_lifetime: float
    size: float
    color: Tuple[int, int, int]  # BGR color
    alpha: float = 1.0


@dataclass
class SplashRing:
    """An expanding ring effect when water hits the fire."""
    x: float
    y: float
    radius: float
    max_radius: float
    lifetime: float
    max_lifetime: float
    alpha: float = 1.0


@dataclass
class SplashConfig:
    """Configuration for the water splash particle system."""
    gravity: float = 350.0
    spread: float = 180.0
    upward_force: float = 200.0
    particles_per_fire: int = 25
    particle_min_size: float = 2.0
    particle_max_size: float = 7.0
    lifetime_min: float = 0.3
    lifetime_max: float = 1.2
    colors: List[Tuple[int, int, int]] = field(
        default_factory=lambda: [
            (255, 200, 100),   # light blue
            (240, 180, 80),    # medium blue
            (220, 160, 60),    # deeper blue
            (255, 230, 180),   # cyan-white (foam)
        ]
    )
    max_particles: int = 500
    splash_ring_radius: int = 15
    splash_ring_lifetime: float = 0.4


class WaterSplashEngine:
    """Particle-based water splash effect engine."""

    def __init__(self, config: SplashConfig = None):
        self.config = config or SplashConfig()
        self.particles: List[Particle] = []
        self.splash_rings: List[SplashRing] = []
        self._dt = 1.0 / 30.0
        self._was_active = False  # track whether particles existed last frame

    def emit_at(self, x: float, y: float, intensity: float = 1.0):
        """Emit a burst of water particles above a fire region."""
        count = int(self.config.particles_per_fire * intensity)
        count = max(3, min(count, self.config.max_particles - len(self.particles)))

        for _ in range(count):
            angle = random.uniform(-1.2, 1.2)
            speed = random.uniform(50, self.config.upward_force)
            start_x = x + random.uniform(-30, 30)
            start_y = y + random.uniform(-20, 10)

            particle = Particle(
                x=start_x,
                y=start_y,
                vx=math.sin(angle) * speed * 0.5 + random.uniform(-30, 30),
                vy=-abs(math.cos(angle) * speed) - random.uniform(0, 50),
                lifetime=random.uniform(self.config.lifetime_min, self.config.lifetime_max),
                max_lifetime=self.config.lifetime_max,
                size=random.uniform(self.config.particle_min_size, self.config.particle_max_size),
                color=random.choice(self.config.colors),
                alpha=1.0,
            )
            self.particles.append(particle)

        ring = SplashRing(
            x=x,
            y=y + 10,
            radius=5,
            max_radius=random.uniform(
                self.config.splash_ring_radius * 0.5,
                self.config.splash_ring_radius * 1.5,
            ),
            lifetime=self.config.splash_ring_lifetime,
            max_lifetime=self.config.splash_ring_lifetime,
        )
        self.splash_rings.append(ring)

    def update(self, dt: float = None):
        """Update particle physics and remove dead particles."""
        if dt is not None:
            self._dt = dt

        for p in self.particles[:]:
            p.vy += self.config.gravity * self._dt
            p.vx *= 0.97
            p.vy *= 0.97
            p.x += p.vx * self._dt
            p.y += p.vy * self._dt
            p.lifetime -= self._dt
            p.alpha = max(0.1, p.lifetime / p.max_lifetime) if p.lifetime > 0 else 0

        self.particles = [p for p in self.particles if p.lifetime > 0]
        if len(self.particles) > self.config.max_particles:
            self.particles = self.particles[-self.config.max_particles:]

        for ring in self.splash_rings[:]:
            ring.lifetime -= self._dt
            ring.radius += (ring.max_radius / ring.max_lifetime) * self._dt
            ring.alpha = max(0, ring.lifetime / ring.max_lifetime)

        self.splash_rings = [r for r in self.splash_rings if r.lifetime > 0]

    def render(self, frame: np.ndarray, fire_regions: List[FireRegion]) -> np.ndarray:
        """
        Render water splash effects onto the frame.

        Emits particles from each detected fire region, updates physics,
        and draws particles.
        """
        if frame is None:
            return frame

        result = frame.copy()

        # Emit particles from each fire region
        for region in fire_regions:
            cx = region.x + region.w // 2
            top_y = region.y - 10
            self.emit_at(cx, top_y, intensity=region.confidence)

        # Update physics
        self.update()

        # Draw splash rings
        for ring in self.splash_rings:
            alpha = ring.alpha
            color = (255, 220, 150)
            cv2.circle(
                result,
                (int(ring.x), int(ring.y)),
                int(ring.radius),
                (int(color[0] * alpha), int(color[1] * alpha), int(color[2] * alpha)),
                2,
                cv2.LINE_AA,
            )
            inner_radius = max(2, int(ring.radius * 0.6))
            cv2.circle(
                result,
                (int(ring.x), int(ring.y)),
                inner_radius,
                (int(255 * alpha), int(255 * alpha), int(255 * alpha)),
                1,
                cv2.LINE_AA,
            )

        # Draw particles
        for p in self.particles:
            alpha = p.alpha
            faded_color = (
                int(p.color[0] * alpha),
                int(p.color[1] * alpha),
                int(p.color[2] * alpha),
            )

            # Main droplet
            cv2.circle(
                result,
                (int(p.x), int(p.y)),
                max(1, int(p.size)),
                faded_color,
                -1,
                cv2.LINE_AA,
            )

            # Bright center for 3D effect
            if p.size > 3:
                inner_size = max(1, int(p.size * 0.4))
                cv2.circle(
                    result,
                    (int(p.x), int(p.y)),
                    inner_size,
                    (255, 255, 255),
                    -1,
                    cv2.LINE_AA,
                )

            # Streak / trail
            if abs(p.vy) > 50 or abs(p.vx) > 30:
                trail_end_x = int(p.x - p.vx * 0.08)
                trail_end_y = int(p.y - p.vy * 0.08)
                cv2.line(
                    result,
                    (int(p.x), int(p.y)),
                    (trail_end_x, trail_end_y),
                    faded_color,
                    max(1, int(p.size * 0.5)),
                    cv2.LINE_AA,
                )

        # Draw water spray status label (Pillow for clean text)
        if self.particles:
            _draw_pil_text(
                result, "Water Spray Active", (10, 52),
                color=(255, 200, 100), font_size=14,
            )
            self._was_active = True
        else:
            self._was_active = False

        return result

    def reset(self):
        """Clear all particles and rings."""
        self.particles.clear()
        self.splash_rings.clear()
        self._was_active = False
