"""Multi-object tracking (ByteTrack) with optional camera motion compensation (CMC).

- On Colab/Kaggle GPU: ``ByteTrackWrapper`` lazily imports ``supervision`` and
  ``CameraMotionEstimator`` lazily uses OpenCV optical flow / affine shift.
- Locally (CPU stdlib only): ``IoUTrackerFallback`` provides deterministic
  persistent tracking for unit tests and lightweight mock pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute IoU between two ``[x1, y1, x2, y2]`` bounding boxes."""
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def apply_bbox_shift(
    bbox_xyxy: Sequence[float],
    dx_px: float,
    dy_px: float,
) -> tuple[float, float, float, float]:
    """Shift a bounding box by camera pan offset ``(dx_px, dy_px)``."""
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    return (x1 + dx_px, y1 + dy_px, x2 + dx_px, y2 + dy_px)


@dataclass(frozen=True)
class Detection:
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0


@dataclass(frozen=True)
class TrackedDetection:
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0


class IoUTrackerFallback:
    """Minimal pure-Python IoU tracker for deterministic CPU testing."""

    def __init__(self, iou_threshold: float = 0.25, max_lost_frames: int = 10) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_lost_frames = int(max_lost_frames)
        self._next_id = 1
        self._tracks: dict[int, tuple[tuple[float, float, float, float], int]] = {}

    def update(
        self,
        detections: Sequence[Detection],
        cam_shift_xy: tuple[float, float] = (0.0, 0.0),
    ) -> list[TrackedDetection]:
        dx, dy = cam_shift_xy
        # Shift existing tracks by estimated camera motion before matching.
        shifted_tracks = {
            tid: (apply_bbox_shift(box, dx, dy), age + 1)
            for tid, (box, age) in self._tracks.items()
            if age < self.max_lost_frames
        }

        matched_tracks: set[int] = set()
        results: list[TrackedDetection] = []

        for det in detections:
            best_tid: int | None = None
            best_iou = self.iou_threshold
            for tid, (tbox, _) in shifted_tracks.items():
                if tid in matched_tracks:
                    continue
                score = bbox_iou(det.bbox_xyxy, tbox)
                if score >= best_iou:
                    best_iou = score
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1
            else:
                matched_tracks.add(best_tid)

            shifted_tracks[best_tid] = (det.bbox_xyxy, 0)
            results.append(
                TrackedDetection(
                    track_id=best_tid,
                    bbox_xyxy=det.bbox_xyxy,
                    confidence=det.confidence,
                    class_id=det.class_id,
                )
            )

        self._tracks = shifted_tracks
        return results


class CameraMotionEstimator:
    """Optional global translation estimator for panning FRC broadcast cameras.

    Lazily imports ``cv2`` and ``numpy``. Returns ``(dx_px, dy_px)`` representing
    the background pixel displacement from the previous frame to the current frame.
    """

    def __init__(self, max_corners: int = 200, quality_level: float = 0.01) -> None:
        self.max_corners = int(max_corners)
        self.quality_level = float(quality_level)
        self._prev_gray: Any = None

    def estimate_shift(self, frame_bgr: Any) -> tuple[float, float]:
        import cv2  # lazy import
        import numpy as np  # lazy import

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None:
            self._prev_gray = gray
            return (0.0, 0.0)

        prev_pts = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=15,
        )
        if prev_pts is None or len(prev_pts) < 6:
            self._prev_gray = gray
            return (0.0, 0.0)

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, prev_pts, None)
        self._prev_gray = gray
        if next_pts is None or status is None:
            return (0.0, 0.0)

        good_prev = prev_pts[status.flatten() == 1]
        good_next = next_pts[status.flatten() == 1]
        if len(good_prev) < 6:
            return (0.0, 0.0)

        deltas = good_next - good_prev
        dx = float(np.median(deltas[:, 0, 0]))
        dy = float(np.median(deltas[:, 0, 1]))
        return (dx, dy)


class ByteTrackWrapper:
    """Colab/Kaggle wrapper around ``supervision.ByteTrack`` with optional CMC."""

    def __init__(
        self,
        frame_rate: int = 30,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        enable_cmc: bool = False,
    ) -> None:
        import supervision as sv  # lazy import

        self._tracker = sv.ByteTrack(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=minimum_matching_threshold,
            frame_rate=frame_rate,
        )
        self._cmc = CameraMotionEstimator() if enable_cmc else None
        self._cum_dx = 0.0
        self._cum_dy = 0.0
        self._sv = sv

    def update(
        self,
        detections: Sequence[Detection],
        frame_bgr: Any | None = None,
    ) -> list[TrackedDetection]:
        import numpy as np  # lazy import

        if self._cmc is not None and frame_bgr is not None:
            dx, dy = self._cmc.estimate_shift(frame_bgr)
            self._cum_dx += dx
            self._cum_dy += dy

        if not detections:
            empty = self._sv.Detections.empty()
            self._tracker.update_with_detections(empty)
            return []

        # Stabilize detections by removing cumulative camera pan before ByteTrack matching.
        cdx, cdy = self._cum_dx, self._cum_dy
        xyxy = np.array(
            [apply_bbox_shift(d.bbox_xyxy, -cdx, -cdy) for d in detections],
            dtype=np.float32,
        )
        confs = np.array([d.confidence for d in detections], dtype=np.float32)
        class_ids = np.array([d.class_id for d in detections], dtype=np.int32)

        sv_dets = self._sv.Detections(xyxy=xyxy, confidence=confs, class_id=class_ids)
        tracked = self._tracker.update_with_detections(sv_dets)

        results: list[TrackedDetection] = []
        if tracked.tracker_id is None:
            return results
        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            raw_box = tuple(float(v) for v in tracked.xyxy[i])
            # Shift tracked boxes back into the current frame's pixel coordinates.
            box = apply_bbox_shift(raw_box, cdx, cdy)
            conf = float(tracked.confidence[i]) if tracked.confidence is not None else 0.0
            cid = int(tracked.class_id[i]) if tracked.class_id is not None else 0
            results.append(
                TrackedDetection(
                    track_id=tid,
                    bbox_xyxy=(box[0], box[1], box[2], box[3]),
                    confidence=conf,
                    class_id=cid,
                )
            )
        return results
