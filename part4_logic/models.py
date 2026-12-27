"""Data models and JSON/JSONL loaders matching the shared contracts/ schemas."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RobotObs:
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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RobotObs":
        bbox = d["bbox_xyxy"]
        return cls(
            frame=int(d["frame"]),
            match_time_s=float(d["match_time_s"]),
            period=str(d["period"]).lower(),
            track_id=int(d["track_id"]),
            team_number=int(d["team_number"]),
            alliance=str(d["alliance"]).lower(),
            bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            x_m=float(d["x_m"]),
            y_m=float(d["y_m"]),
            confidence=float(d["confidence"]),
        )


@dataclass(frozen=True)
class PieceObs:
    frame: int
    match_time_s: float
    piece_track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    center_xy: tuple[float, float]
    x_m: float
    y_m: float
    confidence: float
    source_mode: str = "detector"
    z_m: float | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PieceObs":
        bbox = d["bbox_xyxy"]
        center = d["center_xy"]
        z_val = d.get("z_m")
        return cls(
            frame=int(d["frame"]),
            match_time_s=float(d["match_time_s"]),
            piece_track_id=int(d["piece_track_id"]),
            bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            center_xy=(float(center[0]), float(center[1])),
            x_m=float(d["x_m"]),
            y_m=float(d["y_m"]),
            confidence=float(d["confidence"]),
            source_mode=str(d.get("source_mode", "detector")),
            z_m=float(z_val) if z_val is not None else None,
        )


@dataclass(frozen=True)
class ScoringZone:
    name: str
    zone_type: str  # "box" or "cylinder"
    center_m: tuple[float, float, float]
    alliance: str = "both"
    points: float = 1.0
    size_m: tuple[float, float, float] | None = None
    radius_m: float | None = None
    height_m: float | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScoringZone":
        center = d["center_m"]
        size = d.get("size_m")
        return cls(
            name=str(d["name"]),
            zone_type=str(d["type"]).lower(),
            center_m=(float(center[0]), float(center[1]), float(center[2])),
            alliance=str(d.get("alliance", "both")).lower(),
            points=float(d.get("points", 1.0)),
            size_m=(float(size[0]), float(size[1]), float(size[2])) if size else None,
            radius_m=float(d["radius_m"]) if d.get("radius_m") is not None else None,
            height_m=float(d["height_m"]) if d.get("height_m") is not None else None,
        )


@dataclass(frozen=True)
class GamePieceConfig:
    name: str
    shape: str
    dimensions_m: tuple[float, float, float]
    scoring_zones: list[ScoringZone] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GamePieceConfig":
        dims = d["dimensions_m"]
        zones = [ScoringZone.from_dict(z) for z in d.get("scoring_zones", [])]
        return cls(
            name=str(d["name"]),
            shape=str(d["shape"]),
            dimensions_m=(float(dims[0]), float(dims[1]), float(dims[2])),
            scoring_zones=zones,
        )


@dataclass(frozen=True)
class ActiveWindow:
    """Defines when a scoring zone (or alliance's zones) is active in match time."""

    start_s: float
    end_s: float
    alliance: str = "both"  # "blue", "red", or "both"
    zone_name: str | None = None  # None applies to all zones for that alliance
    active: bool = True

    def matches(self, zone: ScoringZone, match_time_s: float) -> bool:
        if not (self.start_s <= match_time_s <= self.end_s):
            return False
        if self.zone_name is not None and self.zone_name != zone.name:
            return False
        if self.alliance != "both" and zone.alliance != "both" and self.alliance != zone.alliance:
            return False
        return True


@dataclass(frozen=True)
class MatchEvent:
    match_key: str
    team_number: int
    alliance: str
    match_time_s: float
    period: str
    event_type: str  # "pickup", "release", "shot_launched", "score", "score_inactive", "miss"
    target_zone: str | None
    x_m: float
    y_m: float
    confidence: float
    scored: int  # 1 if scored in an active zone, else 0
    piece_track_id: int
    points: float = 0.0


def load_game_piece(path: str | Path) -> GamePieceConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return GamePieceConfig.from_dict(data)


def load_robots_jsonl(path: str | Path) -> list[RobotObs]:
    rows: list[RobotObs] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(RobotObs.from_dict(json.loads(line)))
    return rows


def load_pieces_jsonl(path: str | Path) -> list[PieceObs]:
    rows: list[PieceObs] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(PieceObs.from_dict(json.loads(line)))
    return rows
