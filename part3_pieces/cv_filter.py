"""Classical CV cross-check & fallback module.

Provides:
- OpenCV HSV color thresholding (supporting hue wrap-around for red pieces).
- Per-video median background subtraction to ignore static same-color field
  elements (tape, bumpers, scoring hubs, LEDs).
- Homography-based expected pixel-size filtering.
- Cross-check and fallback fusion with learned detector outputs.

Pure-Python helpers work locally without ``cv2``/``numpy``; fast NumPy/OpenCV
paths are used automatically when those libraries are installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .config import HsvRange
from .homography import FieldHomography
from .tiling import compute_iou_xyxy, nms_xyxy


@dataclass(frozen=True)
class CVFilterConfig:
    """Configuration for classical CV cross-check / fallback."""

    min_size_scale: float = 0.45
    max_size_scale: float = 2.10
    min_box_px: int = 6
    max_box_px: int = 260
    fg_diff_threshold: int = 22
    min_mask_fill: float = 0.15
    cross_check_min_iou: float = 0.20
    cross_check_min_hsv_ratio: float = 0.18
    fallback_confidence: float = 0.40
    aspect_ratio_min: float = 0.35
    aspect_ratio_max: float = 2.85


@dataclass(frozen=True)
class CVCandidate:
    """Bounding box candidate extracted from the classical CV pipeline."""

    bbox_xyxy: tuple[float, float, float, float]
    area_px: int
    fill_ratio: float
    confidence: float


def rgb_to_opencv_hsv(r: int, g: int, b: int) -> tuple[int, int, int]:
    """Convert 8-bit RGB ``(0..255)`` to OpenCV HSV ``(H:0..179, S:0..255, V:0..255)``."""
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    cmax = max(rf, gf, bf)
    cmin = min(rf, gf, bf)
    delta = cmax - cmin

    if delta == 0.0:
        h_deg = 0.0
    elif cmax == rf:
        h_deg = (60.0 * ((gf - bf) / delta)) % 360.0
    elif cmax == gf:
        h_deg = 60.0 * (((bf - rf) / delta) + 2.0)
    else:
        h_deg = 60.0 * (((rf - gf) / delta) + 4.0)

    s = 0.0 if cmax == 0.0 else (delta / cmax) * 255.0
    v = cmax * 255.0
    return (int(round(h_deg * 0.5)) % 180, int(round(s)), int(round(v)))


def hsv_in_range_pixel(
    hsv: tuple[int, int, int],
    hsv_range: HsvRange,
) -> bool:
    """Return True if a single OpenCV HSV pixel falls inside ``hsv_range``."""
    h, s, v = hsv
    lh, ls, lv = hsv_range.low
    hh, hs, hv = hsv_range.high
    if not (ls <= s <= hs and lv <= v <= hv):
        return False
    if hsv_range.wraps_hue:
        return h >= lh or h <= hh
    return lh <= h <= hh


def hsv_mask(frame_bgr: Any, hsv_range: HsvRange) -> Any:
    """Compute binary HSV mask (uint8 0/255) for a BGR image frame."""
    import cv2  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lh, ls, lv = hsv_range.low
    hh, hs, hv = hsv_range.high
    if hsv_range.wraps_hue:
        m1 = cv2.inRange(hsv, np.array([lh, ls, lv], dtype=np.uint8), np.array([179, hs, hv], dtype=np.uint8))
        m2 = cv2.inRange(hsv, np.array([0, ls, lv], dtype=np.uint8), np.array([hh, hs, hv], dtype=np.uint8))
        return cv2.bitwise_or(m1, m2)
    return cv2.inRange(hsv, np.array([lh, ls, lv], dtype=np.uint8), np.array([hh, hs, hv], dtype=np.uint8))


def median_background_rgb(frames: Sequence[Sequence[Sequence[tuple[int, int, int]]]]) -> list[list[tuple[int, int, int]]]:
    """Pure-Python per-pixel median background for tiny synthetic test frames.

    Each frame is ``height x width`` of ``(R, G, B)`` tuples.
    """
    if not frames:
        raise ValueError("Cannot compute median background from zero frames.")
    h = len(frames[0])
    w = len(frames[0][0])
    n = len(frames)
    mid = n // 2
    bg: list[list[tuple[int, int, int]]] = []
    for y in range(h):
        row: list[tuple[int, int, int]] = []
        for x in range(w):
            rs = sorted(f[y][x][0] for f in frames)
            gs = sorted(f[y][x][1] for f in frames)
            bs = sorted(f[y][x][2] for f in frames)
            if n % 2 == 1:
                row.append((rs[mid], gs[mid], bs[mid]))
            else:
                row.append(
                    (
                        (rs[mid - 1] + rs[mid]) // 2,
                        (gs[mid - 1] + gs[mid]) // 2,
                        (bs[mid - 1] + bs[mid]) // 2,
                    )
                )
        bg.append(row)
    return bg


def subtract_background_mask_rgb(
    frame: Sequence[Sequence[tuple[int, int, int]]],
    background: Sequence[Sequence[tuple[int, int, int]]],
    hsv_range: HsvRange,
    diff_threshold: int = 22,
) -> list[list[int]]:
    """Pure-Python combined HSV + median-background foreground mask (0/1).

    Useful for CPU unit tests without OpenCV/NumPy installed.
    """
    h = len(frame)
    w = len(frame[0])
    mask: list[list[int]] = []
    for y in range(h):
        row: list[int] = []
        for x in range(w):
            pr, pg, pb = frame[y][x]
            br, bg_c, bb = background[y][x]
            diff = max(abs(pr - br), abs(pg - bg_c), abs(pb - bb))
            if diff >= diff_threshold and hsv_in_range_pixel(rgb_to_opencv_hsv(pr, pg, pb), hsv_range):
                row.append(1)
            else:
                row.append(0)
        mask.append(row)
    return mask


def connected_components_from_binary_mask(
    mask: Sequence[Sequence[int]],
    min_area_px: int = 1,
) -> list[CVCandidate]:
    """Pure-Python 4-connected component extractor for binary 0/1 masks."""
    h = len(mask)
    if h == 0:
        return []
    w = len(mask[0])
    visited = [[False] * w for _ in range(h)]
    candidates: list[CVCandidate] = []

    for sy in range(h):
        for sx in range(w):
            if not mask[sy][sx] or visited[sy][sx]:
                continue
            stack = [(sx, sy)]
            visited[sy][sx] = True
            min_x = max_x = sx
            min_y = max_y = sy
            area = 0
            while stack:
                cx, cy = stack.pop()
                area += 1
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < w and 0 <= ny < h and not visited[ny][nx] and mask[ny][nx]:
                        visited[ny][nx] = True
                        stack.append((nx, ny))
            if area < min_area_px:
                continue
            bw = max_x - min_x + 1
            bh = max_y - min_y + 1
            fill = area / float(bw * bh)
            conf = min(0.85, max(0.20, 0.35 + 0.50 * fill))
            candidates.append(
                CVCandidate(
                    bbox_xyxy=(float(min_x), float(min_y), float(max_x + 1), float(max_y + 1)),
                    area_px=area,
                    fill_ratio=fill,
                    confidence=conf,
                )
            )
    return candidates


class MedianBackgroundSubtractor:
    """Computes a per-video median background frame to suppress static color."""

    def __init__(self, max_samples: int = 25, diff_threshold: int = 22) -> None:
        self.max_samples = max(3, int(max_samples))
        self.diff_threshold = int(diff_threshold)
        self._samples: list[Any] = []
        self.background: Any | None = None

    def add_sample(self, frame_bgr: Any) -> None:
        if len(self._samples) < self.max_samples:
            self._samples.append(frame_bgr.copy())

    def build(self) -> Any:
        import numpy as np  # type: ignore[import-not-found]

        if not self._samples:
            raise ValueError("No frames added to MedianBackgroundSubtractor.")
        stacked = np.stack(self._samples, axis=0)
        self.background = np.median(stacked, axis=0).astype(np.uint8)
        self._samples.clear()
        return self.background

    def build_from_video(self, video_path: str, sample_count: int | None = None) -> Any:
        """Sample evenly spaced frames from a video file and compute median background."""
        import cv2  # type: ignore[import-not-found]

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for background estimation: {video_path}")
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            target = sample_count or self.max_samples
            self._samples.clear()
            if total > 0 and target > 1:
                step = max(1, total // target)
                indices = list(range(0, total, step))[:target]
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if ok:
                        self._samples.append(frame)
            else:
                while len(self._samples) < target:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    self._samples.append(frame)
        finally:
            cap.release()
        return self.build()

    def foreground_mask(self, frame_bgr: Any) -> Any:
        """Return binary mask (uint8 0/255) of pixels differing from median background."""
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        if self.background is None:
            raise RuntimeError("Background has not been built yet; call build() first.")
        diff = cv2.absdiff(frame_bgr, self.background)
        max_diff = np.max(diff, axis=2)
        return np.where(max_diff >= self.diff_threshold, 255, 0).astype(np.uint8)


def filter_by_expected_size(
    candidates: Sequence[CVCandidate],
    homography: FieldHomography | None,
    dimensions_m: Sequence[float],
    config: CVFilterConfig = CVFilterConfig(),
) -> list[CVCandidate]:
    """Filter candidate bboxes using aspect ratio and homography-predicted pixel size."""
    kept: list[CVCandidate] = []
    for cand in candidates:
        x1, y1, x2, y2 = cand.bbox_xyxy
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            continue
        aspect = w / h
        if not (config.aspect_ratio_min <= aspect <= config.aspect_ratio_max):
            continue
        if cand.fill_ratio < config.min_mask_fill:
            continue
        side_max = max(w, h)
        if homography is not None:
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            min_px, max_px = homography.expected_pixel_size_range(
                cx,
                cy,
                dimensions_m,
                min_scale=config.min_size_scale,
                max_scale=config.max_size_scale,
            )
            min_px = max(float(config.min_box_px), min_px)
            max_px = min(float(config.max_box_px), max_px) if config.max_box_px > 0 else max_px
            if not (min_px <= side_max <= max(min_px, max_px)):
                continue
        else:
            if not (config.min_box_px <= side_max <= config.max_box_px):
                continue
        kept.append(cand)
    return kept


def extract_cv_candidates(
    frame_bgr: Any,
    hsv_range: HsvRange,
    dimensions_m: Sequence[float],
    homography: FieldHomography | None = None,
    bg_subtractor: MedianBackgroundSubtractor | None = None,
    config: CVFilterConfig = CVFilterConfig(),
) -> list[CVCandidate]:
    """Extract size-filtered classical CV candidates from a BGR video frame."""
    import cv2  # type: ignore[import-not-found]

    color_mask = hsv_mask(frame_bgr, hsv_range)
    if bg_subtractor is not None and bg_subtractor.background is not None:
        fg_mask = bg_subtractor.foreground_mask(frame_bgr)
        mask = cv2.bitwise_and(color_mask, fg_mask)
    else:
        mask = color_mask

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw: list[CVCandidate] = []
    for cnt in contours:
        area = int(cv2.contourArea(cnt))
        if area < max(4, config.min_box_px * 2):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        fill = area / float(max(1, w * h))
        conf = min(0.85, max(config.fallback_confidence * 0.7, 0.30 + 0.50 * fill))
        raw.append(
            CVCandidate(
                bbox_xyxy=(float(x), float(y), float(x + w), float(y + h)),
                area_px=area,
                fill_ratio=fill,
                confidence=conf,
            )
        )
    return filter_by_expected_size(raw, homography=homography, dimensions_m=dimensions_m, config=config)


def cross_check_detections(
    detector_boxes: Sequence[tuple[float, float, float, float]],
    detector_confs: Sequence[float],
    cv_candidates: Sequence[CVCandidate],
    base_source_mode: str,
    enable_fallback: bool = True,
    config: CVFilterConfig = CVFilterConfig(),
) -> list[tuple[tuple[float, float, float, float], float, str]]:
    """Fuse learned detector boxes with classical CV candidates.

    Returns list of ``(bbox_xyxy, confidence, source_mode)`` tuples:
    - Detector boxes confirmed by a CV candidate get a small confidence boost
      and ``f"{base_source_mode}+cv"``.
    - Unconfirmed detector boxes are kept with their original ``base_source_mode``
      (slightly attenuated confidence only if CV candidates exist elsewhere).
    - When ``enable_fallback`` is True, strong unmatched CV candidates are added
      with ``source_mode="cv-fallback"``.
    """
    fused: list[tuple[tuple[float, float, float, float], float, str]] = []
    matched_cv: set[int] = set()

    for box, conf in zip(detector_boxes, detector_confs):
        best_iou = 0.0
        best_idx = -1
        for idx, cand in enumerate(cv_candidates):
            iou = compute_iou_xyxy(box, cand.bbox_xyxy)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= config.cross_check_min_iou:
            matched_cv.add(best_idx)
            boosted = min(1.0, float(conf) + 0.08 * (1.0 - float(conf)))
            fused.append((box, boosted, f"{base_source_mode}+cv"))
        else:
            fused.append((box, float(conf), base_source_mode))

    if enable_fallback:
        for idx, cand in enumerate(cv_candidates):
            if idx in matched_cv:
                continue
            fused.append((cand.bbox_xyxy, min(cand.confidence, config.fallback_confidence + 0.25), "cv-fallback"))

    if len(fused) > 1:
        boxes = [item[0] for item in fused]
        scores = [item[1] for item in fused]
        keep = nms_xyxy(boxes, scores, iou_threshold=0.55)
        fused = [fused[i] for i in keep]

    return fused
