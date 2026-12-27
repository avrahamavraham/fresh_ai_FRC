"""Overlapping tile generation and cross-tile NMS for high-res YOLO inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Tile:
    """Pixel crop region in ``(x1, y1, x2, y2)`` coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def as_xyxy(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


def _axis_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if tile_size >= length:
        return [0]
    starts: list[int] = []
    pos = 0
    last_start = length - tile_size
    while pos < last_start:
        starts.append(pos)
        pos += stride
    starts.append(last_start)
    return starts


def generate_tiles(
    frame_width: int,
    frame_height: int,
    tile_size: int = 960,
    overlap: float = 0.2,
) -> list[Tile]:
    """Generate overlapping square tiles covering the entire frame.

    For a 1920x1080 frame with ``tile_size=960, overlap=0.2``, this yields
    overlapping 960x960 crops that preserve small FRC game pieces while
    guaranteeing full coverage along the right and bottom edges.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive.")
    if tile_size <= 0:
        raise ValueError("tile_size must be positive.")
    if not (0.0 <= overlap < 1.0):
        raise ValueError("overlap must be in [0.0, 1.0).")

    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    xs = _axis_starts(frame_width, tile_size, stride)
    ys = _axis_starts(frame_height, tile_size, stride)

    tiles: list[Tile] = []
    for y1 in ys:
        y2 = min(frame_height, y1 + tile_size)
        for x1 in xs:
            x2 = min(frame_width, x1 + tile_size)
            tiles.append(Tile(x1=x1, y1=y1, x2=x2, y2=y2))
    return tiles


def compute_iou_xyxy(
    box_a: Sequence[float],
    box_b: Sequence[float],
) -> float:
    """Compute Intersection-over-Union (IoU) for two ``[x1, y1, x2, y2]`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def nms_xyxy(
    boxes: Sequence[tuple[float, float, float, float]],
    scores: Sequence[float],
    iou_threshold: float = 0.5,
) -> list[int]:
    """Pure-Python Non-Maximum Suppression returning kept indices."""
    if len(boxes) != len(scores):
        raise ValueError("boxes and scores must have the same length.")
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    kept: list[int] = []
    while order:
        current = order.pop(0)
        kept.append(current)
        order = [
            idx
            for idx in order
            if compute_iou_xyxy(boxes[current], boxes[idx]) < iou_threshold
        ]
    return kept
