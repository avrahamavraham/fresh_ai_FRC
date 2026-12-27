"""Schema, validation, and JSONL I/O for ``pieces.jsonl``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

REQUIRED_FIELDS: tuple[str, ...] = (
    "frame",
    "match_time_s",
    "piece_track_id",
    "bbox_xyxy",
    "center_xy",
    "x_m",
    "y_m",
    "confidence",
    "source_mode",
)


@dataclass(frozen=True)
class PieceRecord:
    """Single tracked game-piece observation in ``pieces.jsonl``."""

    frame: int
    match_time_s: float
    piece_track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    center_xy: tuple[float, float]
    x_m: float
    y_m: float
    confidence: float
    source_mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": int(self.frame),
            "match_time_s": round(float(self.match_time_s), 4),
            "piece_track_id": int(self.piece_track_id),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "center_xy": [round(float(v), 2) for v in self.center_xy],
            "x_m": round(float(self.x_m), 4),
            "y_m": round(float(self.y_m), 4),
            "confidence": round(float(self.confidence), 4),
            "source_mode": str(self.source_mode),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PieceRecord":
        validate_piece_record(data)
        bbox = data["bbox_xyxy"]
        center = data["center_xy"]
        return cls(
            frame=int(data["frame"]),
            match_time_s=float(data["match_time_s"]),
            piece_track_id=int(data["piece_track_id"]),
            bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            center_xy=(float(center[0]), float(center[1])),
            x_m=float(data["x_m"]),
            y_m=float(data["y_m"]),
            confidence=float(data["confidence"]),
            source_mode=str(data["source_mode"]),
        )


def validate_piece_record(data: dict[str, Any]) -> None:
    """Validate a single ``pieces.jsonl`` JSON object. Raises ``ValueError`` on failure."""
    if not isinstance(data, dict):
        raise ValueError(f"Piece record must be a JSON object, got {type(data).__name__}.")

    missing = [k for k in REQUIRED_FIELDS if k not in data]
    if missing:
        raise ValueError(f"Piece record missing required fields: {', '.join(missing)}")

    if not isinstance(data["frame"], int) or isinstance(data["frame"], bool) or data["frame"] < 0:
        raise ValueError(f"'frame' must be a non-negative int, got {data['frame']!r}.")

    if not isinstance(data["piece_track_id"], int) or isinstance(data["piece_track_id"], bool):
        raise ValueError(f"'piece_track_id' must be an int, got {data['piece_track_id']!r}.")

    match_time = float(data["match_time_s"])
    if match_time < 0.0:
        raise ValueError(f"'match_time_s' must be >= 0, got {match_time}.")

    bbox = data["bbox_xyxy"]
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"'bbox_xyxy' must be a 4-element list, got {bbox!r}.")
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"'bbox_xyxy' must have x2>x1 and y2>y1, got {bbox!r}.")

    center = data["center_xy"]
    if not isinstance(center, (list, tuple)) or len(center) != 2:
        raise ValueError(f"'center_xy' must be a 2-element list, got {center!r}.")

    # Ensure x_m and y_m are numeric.
    float(data["x_m"])
    float(data["y_m"])

    conf = float(data["confidence"])
    if not (0.0 <= conf <= 1.0):
        raise ValueError(f"'confidence' must be in [0.0, 1.0], got {conf}.")

    source_mode = data["source_mode"]
    if not isinstance(source_mode, str) or not source_mode.strip():
        raise ValueError(f"'source_mode' must be a non-empty string, got {source_mode!r}.")


def load_pieces_jsonl(path: str | Path) -> list[PieceRecord]:
    """Load and validate all records from a ``pieces.jsonl`` file."""
    p = Path(path)
    records: list[PieceRecord] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                records.append(PieceRecord.from_dict(obj))
            except Exception as exc:
                raise ValueError(f"Invalid record at {p}:{line_no}: {exc}") from exc
    return records


def write_pieces_jsonl(records: Iterable[PieceRecord], path: str | Path) -> int:
    """Write ``PieceRecord`` items to JSONL and return the count written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.to_json() + "\n")
            count += 1
    return count
