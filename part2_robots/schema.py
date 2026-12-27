"""Schema, validation, and JSONL I/O for ``robots.jsonl``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

REQUIRED_FIELDS: tuple[str, ...] = (
    "frame",
    "match_time_s",
    "period",
    "track_id",
    "team_number",
    "alliance",
    "bbox_xyxy",
    "x_m",
    "y_m",
    "confidence",
)

VALID_PERIODS: frozenset[str] = frozenset({"auto", "teleop", "pause", "unknown"})
VALID_ALLIANCES: frozenset[str] = frozenset({"red", "blue", "unknown"})


@dataclass(frozen=True)
class RobotRecord:
    """Single tracked robot observation in ``robots.jsonl``."""

    frame: int
    match_time_s: float
    period: str
    track_id: int
    team_number: int
    alliance: str
    bbox_xyxy: tuple[float, float, float, float]
    x_m: float
    y_m: float
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": int(self.frame),
            "match_time_s": round(float(self.match_time_s), 4),
            "period": str(self.period).lower(),
            "track_id": int(self.track_id),
            "team_number": int(self.team_number),
            "alliance": str(self.alliance).lower(),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "x_m": round(float(self.x_m), 4),
            "y_m": round(float(self.y_m), 4),
            "confidence": round(float(self.confidence), 4),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RobotRecord":
        validate_robot_record(data)
        bbox = data["bbox_xyxy"]
        return cls(
            frame=int(data["frame"]),
            match_time_s=float(data["match_time_s"]),
            period=str(data["period"]).lower(),
            track_id=int(data["track_id"]),
            team_number=int(data["team_number"]),
            alliance=str(data["alliance"]).lower(),
            bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            x_m=float(data["x_m"]),
            y_m=float(data["y_m"]),
            confidence=float(data["confidence"]),
        )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_robot_record(data: dict[str, Any]) -> None:
    """Validate a single ``robots.jsonl`` JSON object. Raises ``ValueError`` on failure."""
    if not isinstance(data, dict):
        raise ValueError(f"Robot record must be a JSON object, got {type(data).__name__}.")

    missing = [k for k in REQUIRED_FIELDS if k not in data]
    if missing:
        raise ValueError(f"Robot record missing required fields: {', '.join(missing)}")

    if not _is_int(data["frame"]) or data["frame"] < 0:
        raise ValueError(f"'frame' must be a non-negative int, got {data['frame']!r}.")

    match_time = float(data["match_time_s"])
    if match_time < 0.0:
        raise ValueError(f"'match_time_s' must be >= 0, got {match_time}.")

    period = str(data["period"]).lower()
    if period not in VALID_PERIODS:
        raise ValueError(
            f"'period' must be one of {sorted(VALID_PERIODS)}, got {data['period']!r}."
        )

    if not _is_int(data["track_id"]):
        raise ValueError(f"'track_id' must be an int, got {data['track_id']!r}.")

    if not _is_int(data["team_number"]) or data["team_number"] < 0:
        raise ValueError(
            f"'team_number' must be a non-negative int, got {data['team_number']!r}."
        )

    alliance = str(data["alliance"]).lower()
    if alliance not in VALID_ALLIANCES:
        raise ValueError(
            f"'alliance' must be one of {sorted(VALID_ALLIANCES)}, got {data['alliance']!r}."
        )

    bbox = data["bbox_xyxy"]
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"'bbox_xyxy' must be a 4-element list, got {bbox!r}.")
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"'bbox_xyxy' must have x2>x1 and y2>y1, got {bbox!r}.")

    float(data["x_m"])
    float(data["y_m"])

    conf = float(data["confidence"])
    if not (0.0 <= conf <= 1.0):
        raise ValueError(f"'confidence' must be in [0.0, 1.0], got {conf}.")


def load_robots_jsonl(path: str | Path) -> list[RobotRecord]:
    """Load and validate all records from a ``robots.jsonl`` file."""
    p = Path(path)
    records: list[RobotRecord] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                records.append(RobotRecord.from_dict(obj))
            except Exception as exc:
                raise ValueError(f"Invalid record at {p}:{line_no}: {exc}") from exc
    return records


def write_robots_jsonl(records: Iterable[RobotRecord], path: str | Path) -> int:
    """Write ``RobotRecord`` items to JSONL and return the count written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.to_json() + "\n")
            count += 1
    return count
