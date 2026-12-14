"""Classical crack segmentation. All thresholds act on 8-bit responses.

The two phases deliberately use different evidence. A connected dark region
supports detection, while local contrast controls which pixels form its contour.
No data loader or ground truth is used by the predictor.
"""
from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class Settings:
    background: int = 61
    span: int = 70
    quantile: float = 0.95
    neighborhood: int = 21
    half: float = 0.5
    relaxation: float = 0.5

    def __post_init__(self):
        if any(k < 3 or k % 2 == 0 for k in (self.background, self.neighborhood)):
            raise ValueError("Window sizes must be odd and >= 3")
        if self.span < 1 or not 0 < self.quantile <= 1:
            raise ValueError("Require span >= 1 and 0 < quantile <= 1")
        if not 0 <= self.half <= 1 or not 0 <= self.relaxation <= 1:
            raise ValueError("Both contour parameters must be in [0,1]")


DEFAULT = Settings()


def check_gray(image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 2 or image.size == 0:
        raise ValueError("Use a nonempty 2D uint8 grayscale array")


def otsu(score: np.ndarray) -> int:
    """Maximize between-class variance. First maximizer wins (integer bins)."""
    check_gray(score)
    hist = np.bincount(score.ravel(), minlength=256).astype(np.float64)
    n = hist.cumsum()
    s = (hist * np.arange(256)).cumsum()
    valid = (n > 0) & (n < score.size)
    if not valid.any():
        return int(score.flat[0])  # No split: a strict threshold gives the empty set.
    w0, w1 = n[valid], score.size - n[valid]
    delta = s[valid] / w0 - (s[-1] - s[valid]) / w1
    var = np.zeros(256)
    var[valid] = w0 * w1 * delta ** 2  # common divisor N^2 cancels
    return int(var.argmax())


def quantile8(score: np.ndarray, q: float) -> int:
    """Left inverse of the empirical CDF. Includes zeros, no interpolation."""
    check_gray(score)
    if not 0 < q <= 1:
        raise ValueError("Expected 0 < q <= 1")
    cdf = np.bincount(score.ravel(), minlength=256).cumsum()
    return int(np.searchsorted(cdf, q * score.size))


def relative(dark: np.ndarray, light: np.ndarray) -> np.ndarray:
    """255 * max(light-dark,0) / max(light,1); OpenCV saturation & rounding."""
    return cv2.divide(cv2.subtract(light, dark), cv2.max(light, 1), scale=255)


def long_regions(mask: np.ndarray, span: int) -> np.ndarray:
    """Keep 8-connected components by bounding-box span, not area or arc length."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    keep = np.maximum(stats[:, cv2.CC_STAT_WIDTH],
                      stats[:, cv2.CC_STAT_HEIGHT]) >= span
    keep[0] = False
    return keep[labels]


def contour(score: np.ndarray, support: np.ndarray, cfg: Settings = DEFAULT
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Remove weak halo pixels with a local peak and a support-dependent cutoff."""
    size = (cfg.neighborhood,) * 2
    rho = cv2.blur(support.astype(np.float32), size, borderType=cv2.BORDER_REFLECT_101)
    peak = cv2.dilate(score, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, size))
    cut = cfg.half * (1.0 - cfg.relaxation * rho) * peak
    return support & (score >= cut), rho, peak, cut


def trace(gray: np.ndarray, cfg: Settings = DEFAULT) -> Dict:
    """Return the final boolean mask plus every teaching/diagnostic intermediate."""
    check_gray(gray)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1)
    background = cv2.medianBlur(smooth, cfg.background)
    dark = relative(smooth, background)
    bright = relative(background, smooth)
    t_otsu = otsu(dark)
    t_texture = quantile8(bright, cfg.quantile)
    threshold = max(t_otsu, t_texture)
    binary = dark > threshold
    support = long_regions(binary, cfg.span)
    mask, density, peak, cutoff = contour(dark, support, cfg)
    return dict(gray=gray, smooth=smooth, background=background, dark=dark,
                bright=bright, binary=binary, support=support, density=density,
                peak=peak, cutoff=cutoff, mask=mask, t_otsu=t_otsu,
                t_texture=t_texture, threshold=threshold)


def segment(gray: np.ndarray, cfg: Settings = DEFAULT) -> np.ndarray:
    """Predict crack pixels; never accepts labels, training data or weights."""
    return trace(gray, cfg)["mask"]
