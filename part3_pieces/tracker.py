"""Game piece tracking across video frames.

Includes:
- ``VelocityKalmanTracker``: pure-Python constant-velocity Kalman-style
  tracker designed for fast-moving FRC projectiles (where frame-to-frame IoU
  can drop to 0).
- ``ByteTrackAdapter``: optional wrapper around ``supervision.ByteTrack`` on
  Colab/Kaggle GPU environments, falling back seamlessly to
  ``VelocityKalmanTracker`` when ``supervision`` is not installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from .tiling import compute_iou_xyxy


@dataclass
class TrackState:
    """Internal state for a single tracked game piece."""

    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    cx: float
    cy: float
    vx: float = 0.0
    vy: float = 0.0
    confidence: float = 0.0
    source_mode: str = "detector"
    hits: int = 1
    missed: int = 0
    last_frame: int = 0

    @property
    def center_xy(self) -> tuple[float, float]:
        return (self.cx, self.cy)

    def predict_center(self, dt_frames: int = 1) -> tuple[float, float]:
        return (self.cx + self.vx * dt_frames, self.cy + self.vy * dt_frames)

    def predict_bbox(self, dt_frames: int = 1) -> tuple[float, float, float, float]:
        dx = self.vx * dt_frames
        dy = self.vy * dt_frames
        x1, y1, x2, y2 = self.bbox_xyxy
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)


@dataclass
class _MatchInput:
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    source_mode: str
    cx: float = field(init=False)
    cy: float = field(init=False)

    def __post_init__(self) -> None:
        self.cx = 0.5 * (self.bbox_xyxy[0] + self.bbox_xyxy[2])
        self.cy = 0.5 * (self.bbox_xyxy[1] + self.bbox_xyxy[3])


class VelocityKalmanTracker:
    """Constant-velocity alpha-beta (Kalman-like) multi-object tracker.

    Combines IoU gating with velocity-predicted center distance so fast FRC
    projectiles keep their ``piece_track_id`` even when consecutive bboxes do
    not overlap.
    """

    def __init__(
        self,
        max_missed_frames: int = 10,
        max_center_dist_px: float = 160.0,
        min_iou: float = 0.15,
        velocity_alpha: float = 0.6,
        min_hits_to_emit: int = 1,
    ) -> None:
        self.max_missed_frames = max(0, int(max_missed_frames))
        self.max_center_dist_px = float(max_center_dist_px)
        self.min_iou = float(min_iou)
        self.velocity_alpha = max(0.0, min(1.0, float(velocity_alpha)))
        self.min_hits_to_emit = max(1, int(min_hits_to_emit))
        self._next_id = 1
        self._tracks: dict[int, TrackState] = {}

    @property
    def active_tracks(self) -> list[TrackState]:
        return list(self._tracks.values())

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(
        self,
        frame_idx: int,
        detections: Sequence[tuple[tuple[float, float, float, float], float, str]],
    ) -> list[TrackState]:
        """Update tracker with detections for ``frame_idx``.

        Each detection is ``(bbox_xyxy, confidence, source_mode)``.
        Returns the list of active tracks updated on this frame that satisfy
        ``min_hits_to_emit``.
        """
        det_items = [
            _MatchInput(bbox_xyxy=b, confidence=float(c), source_mode=str(s))
            for b, c, s in detections
        ]

        # Build candidate (cost, track_id, det_idx) pairs sorted best-first.
        candidates: list[tuple[float, int, int]] = []
        for tid, trk in self._tracks.items():
            dt = max(1, frame_idx - trk.last_frame)
            pred_x, pred_y = trk.predict_center(dt)
            pred_box = trk.predict_bbox(dt)
            dist_limit = self.max_center_dist_px * (1.0 + 0.25 * (dt - 1))
            for d_idx, det in enumerate(det_items):
                dist = math.hypot(det.cx - pred_x, det.cy - pred_y)
                iou = max(
                    compute_iou_xyxy(pred_box, det.bbox_xyxy),
                    compute_iou_xyxy(trk.bbox_xyxy, det.bbox_xyxy),
                )
                if iou >= self.min_iou or dist <= dist_limit:
                    # Lower cost is better; reward IoU strongly, penalize distance.
                    cost = (dist / max(1.0, self.max_center_dist_px)) - 0.8 * iou
                    candidates.append((cost, tid, d_idx))

        candidates.sort(key=lambda item: item[0])
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        updated_tracks: list[TrackState] = []

        for _, tid, d_idx in candidates:
            if tid in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(d_idx)
            trk = self._tracks[tid]
            det = det_items[d_idx]
            dt = max(1, frame_idx - trk.last_frame)
            inst_vx = (det.cx - trk.cx) / dt
            inst_vy = (det.cy - trk.cy) / dt
            a = self.velocity_alpha
            trk.vx = a * inst_vx + (1.0 - a) * trk.vx
            trk.vy = a * inst_vy + (1.0 - a) * trk.vy
            trk.cx = det.cx
            trk.cy = det.cy
            trk.bbox_xyxy = det.bbox_xyxy
            trk.confidence = det.confidence
            trk.source_mode = det.source_mode
            trk.hits += 1
            trk.missed = 0
            trk.last_frame = frame_idx
            updated_tracks.append(trk)

        # Age unmatched tracks and prune stale ones.
        stale_ids: list[int] = []
        for tid, trk in self._tracks.items():
            if tid not in matched_tracks:
                trk.missed += 1
                if trk.missed > self.max_missed_frames:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self._tracks[tid]

        # Spawn new tracks for unmatched detections.
        for d_idx, det in enumerate(det_items):
            if d_idx in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            trk = TrackState(
                track_id=tid,
                bbox_xyxy=det.bbox_xyxy,
                cx=det.cx,
                cy=det.cy,
                vx=0.0,
                vy=0.0,
                confidence=det.confidence,
                source_mode=det.source_mode,
                hits=1,
                missed=0,
                last_frame=frame_idx,
            )
            self._tracks[tid] = trk
            updated_tracks.append(trk)

        return [t for t in updated_tracks if t.hits >= self.min_hits_to_emit]


class ByteTrackAdapter:
    """ByteTrack wrapper using ``supervision`` when installed, else VelocityKalmanTracker."""

    def __init__(
        self,
        frame_rate: float = 30.0,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 15,
        minimum_matching_threshold: float = 0.8,
        fallback_kwargs: dict | None = None,
    ) -> None:
        self.backend_name = "velocity-kalman-fallback"
        self._sv = None
        self._tracker = None
        self._fallback = VelocityKalmanTracker(**(fallback_kwargs or {}))
        try:
            import supervision as sv  # type: ignore[import-not-found]

            self._sv = sv
            self._tracker = sv.ByteTrack(
                track_activation_threshold=track_activation_threshold,
                lost_track_buffer=lost_track_buffer,
                minimum_matching_threshold=minimum_matching_threshold,
                frame_rate=int(round(frame_rate)),
            )
            self.backend_name = "bytetrack"
        except Exception:
            self._sv = None
            self._tracker = None

    def reset(self) -> None:
        if self._tracker is not None:
            self._tracker.reset()
        self._fallback.reset()

    def update(
        self,
        frame_idx: int,
        detections: Sequence[tuple[tuple[float, float, float, float], float, str]],
    ) -> list[TrackState]:
        if self._sv is None or self._tracker is None:
            return self._fallback.update(frame_idx, detections)

        import numpy as np  # type: ignore[import-not-found]

        if not detections:
            empty = self._sv.Detections.empty()
            self._tracker.update_with_detections(empty)
            return []

        xyxy = np.array([d[0] for d in detections], dtype=np.float32)
        confs = np.array([d[1] for d in detections], dtype=np.float32)
        class_ids = np.zeros(len(detections), dtype=int)
        sv_dets = self._sv.Detections(xyxy=xyxy, confidence=confs, class_id=class_ids)
        tracked = self._tracker.update_with_detections(sv_dets)

        results: list[TrackState] = []
        if tracked.tracker_id is None:
            return results
        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            x1, y1, x2, y2 = (float(v) for v in tracked.xyxy[i])
            conf = float(tracked.confidence[i]) if tracked.confidence is not None else 0.0
            # Match closest input detection to preserve source_mode label.
            best_mode = detections[0][2]
            best_iou = -1.0
            for db, _, dm in detections:
                iou = compute_iou_xyxy((x1, y1, x2, y2), db)
                if iou > best_iou:
                    best_iou = iou
                    best_mode = dm
            results.append(
                TrackState(
                    track_id=tid,
                    bbox_xyxy=(x1, y1, x2, y2),
                    cx=0.5 * (x1 + x2),
                    cy=0.5 * (y1 + y2),
                    confidence=conf,
                    source_mode=best_mode,
                    last_frame=frame_idx,
                )
            )
        return results
