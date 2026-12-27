"""Alliance bumper classification using lower-third HSV red vs. blue ratios.

OpenCV HSV convention is used everywhere:
- Hue ``H`` in ``[0, 179]`` (red wraps around 0/179)
- Saturation ``S`` in ``[0, 255]``
- Value ``V`` in ``[0, 255]``

Core math functions are pure Python (stdlib only) so local unit tests run
without ``numpy`` or ``opencv-python``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class AllianceHSVConfig:
    """Thresholds for red/blue bumper classification."""

    red_low1: tuple[int, int, int] = (0, 80, 60)
    red_high1: tuple[int, int, int] = (12, 255, 255)
    red_low2: tuple[int, int, int] = (168, 80, 60)
    red_high2: tuple[int, int, int] = (179, 255, 255)
    blue_low: tuple[int, int, int] = (98, 80, 60)
    blue_high: tuple[int, int, int] = (135, 255, 255)
    min_colored_fraction: float = 0.04
    min_dominance_ratio: float = 1.25


def lower_third_bbox(
    bbox_xyxy: Sequence[float],
    frame_shape: tuple[int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Return integer pixel crop ``(x1, y1_lower, x2, y2)`` covering the lower third."""
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    h = y2 - y1
    ly1 = y1 + (2.0 / 3.0) * h
    ix1, iy1, ix2, iy2 = int(round(x1)), int(round(ly1)), int(round(x2)), int(round(y2))
    if frame_shape is not None:
        fh, fw = int(frame_shape[0]), int(frame_shape[1])
        ix1 = max(0, min(ix1, fw))
        ix2 = max(ix1, min(ix2, fw))
        iy1 = max(0, min(iy1, fh))
        iy2 = max(iy1, min(iy2, fh))
    return (ix1, iy1, ix2, iy2)


def rgb_to_opencv_hsv(r: int, g: int, b: int) -> tuple[int, int, int]:
    """Convert 8-bit RGB ``(0..255)`` to OpenCV HSV ``(H: 0..179, S: 0..255, V: 0..255)``."""
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    cmax = max(rf, gf, bf)
    cmin = min(rf, gf, bf)
    delta = cmax - cmin

    if delta == 0.0:
        h_deg = 0.0
    elif cmax == rf:
        h_deg = 60.0 * (((gf - bf) / delta) % 6.0)
    elif cmax == gf:
        h_deg = 60.0 * (((bf - rf) / delta) + 2.0)
    else:
        h_deg = 60.0 * (((rf - gf) / delta) + 4.0)

    s = 0.0 if cmax == 0.0 else delta / cmax
    v = cmax
    return (int(round(h_deg * 0.5)) % 180, int(round(s * 255.0)), int(round(v * 255.0)))


def _in_range(
    hsv: tuple[int, int, int],
    low: tuple[int, int, int],
    high: tuple[int, int, int],
) -> bool:
    return (
        low[0] <= hsv[0] <= high[0]
        and low[1] <= hsv[1] <= high[1]
        and low[2] <= hsv[2] <= high[2]
    )


def classify_hsv_pixels(
    hsv_pixels: Iterable[tuple[int, int, int]],
    config: AllianceHSVConfig | None = None,
) -> tuple[str, float, float]:
    """Classify an iterable of OpenCV HSV pixels as ``('red'|'blue'|'unknown', red_frac, blue_frac)``."""
    cfg = config or AllianceHSVConfig()
    total = 0
    red_count = 0
    blue_count = 0
    for px in hsv_pixels:
        total += 1
        if _in_range(px, cfg.red_low1, cfg.red_high1) or _in_range(px, cfg.red_low2, cfg.red_high2):
            red_count += 1
        elif _in_range(px, cfg.blue_low, cfg.blue_high):
            blue_count += 1

    if total == 0:
        return ("unknown", 0.0, 0.0)

    red_frac = red_count / total
    blue_frac = blue_count / total
    return (decide_alliance(red_frac, blue_frac, cfg), red_frac, blue_frac)


def decide_alliance(
    red_frac: float,
    blue_frac: float,
    config: AllianceHSVConfig | None = None,
) -> str:
    """Decide ``'red'``, ``'blue'``, or ``'unknown'`` from red/blue pixel fractions."""
    cfg = config or AllianceHSVConfig()
    max_frac = max(red_frac, blue_frac)
    if max_frac < cfg.min_colored_fraction:
        return "unknown"
    if red_frac >= blue_frac * cfg.min_dominance_ratio:
        return "red"
    if blue_frac >= red_frac * cfg.min_dominance_ratio:
        return "blue"
    return "unknown"


def classify_alliance_from_frame(
    frame_bgr: Any,
    bbox_xyxy: Sequence[float],
    config: AllianceHSVConfig | None = None,
) -> tuple[str, float, float]:
    """Fast OpenCV path for Colab/Kaggle: classify lower third of ``bbox_xyxy`` in BGR frame."""
    import cv2  # lazy import
    import numpy as np  # lazy import

    cfg = config or AllianceHSVConfig()
    fh, fw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = lower_third_bbox(bbox_xyxy, (fh, fw))
    if x2 <= x1 or y2 <= y1:
        return ("unknown", 0.0, 0.0)

    roi_bgr = frame_bgr[y1:y2, x1:x2]
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    mask_red1 = cv2.inRange(roi_hsv, np.array(cfg.red_low1), np.array(cfg.red_high1))
    mask_red2 = cv2.inRange(roi_hsv, np.array(cfg.red_low2), np.array(cfg.red_high2))
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    mask_blue = cv2.inRange(roi_hsv, np.array(cfg.blue_low), np.array(cfg.blue_high))

    total = float(roi_hsv.shape[0] * roi_hsv.shape[1])
    if total <= 0.0:
        return ("unknown", 0.0, 0.0)

    red_frac = float(cv2.countNonZero(mask_red)) / total
    blue_frac = float(cv2.countNonZero(mask_blue)) / total
    return (decide_alliance(red_frac, blue_frac, cfg), red_frac, blue_frac)


class TrackAllianceVoter:
    """Temporal majority-vote smoother for per-tracklet alliance labels."""

    def __init__(self, min_votes: int = 1) -> None:
        self.min_votes = max(1, int(min_votes))
        self._votes: dict[int, Counter[str]] = defaultdict(Counter)

    def update(self, track_id: int, alliance: str, weight: float = 1.0) -> str:
        """Record a frame vote for ``track_id`` and return the current consensus alliance."""
        label = alliance.lower()
        if label in ("red", "blue"):
            self._votes[int(track_id)][label] += weight  # type: ignore[assignment]
        return self.get(track_id)

    def get(self, track_id: int) -> str:
        counts = self._votes.get(int(track_id))
        if not counts:
            return "unknown"
        total = counts["red"] + counts["blue"]
        if total < self.min_votes:
            return "unknown"
        if counts["red"] > counts["blue"]:
            return "red"
        if counts["blue"] > counts["red"]:
            return "blue"
        return "unknown"
