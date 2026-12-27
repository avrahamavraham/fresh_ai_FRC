"""Loader and validator for ``contracts/game_piece.json``."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class HsvRange:
    """OpenCV HSV threshold bounds (H: 0..179, S: 0..255, V: 0..255)."""

    low: tuple[int, int, int]
    high: tuple[int, int, int]

    def __post_init__(self) -> None:
        if len(self.low) != 3 or len(self.high) != 3:
            raise ValueError("hsv_range low/high must each have 3 integers [H, S, V].")
        for label, values in (("low", self.low), ("high", self.high)):
            h, s, v = values
            if not (0 <= h <= 179):
                raise ValueError(f"hsv_range.{label}[0] (H) must be in 0..179, got {h}.")
            if not (0 <= s <= 255 and 0 <= v <= 255):
                raise ValueError(f"hsv_range.{label}[1..2] (S,V) must be in 0..255, got {values}.")
        if self.low[1] > self.high[1] or self.low[2] > self.high[2]:
            raise ValueError(
                f"hsv_range S/V low bounds must be <= high bounds (got {self.low} .. {self.high})."
            )

    @property
    def wraps_hue(self) -> bool:
        """True when hue wraps across 179->0 (common for red game pieces)."""
        return self.low[0] > self.high[0]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HsvRange":
        if "low" not in data or "high" not in data:
            raise ValueError("hsv_range must contain 'low' and 'high' keys.")
        return cls(
            low=tuple(int(x) for x in data["low"]),  # type: ignore[arg-type]
            high=tuple(int(x) for x in data["high"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class GamePieceContract:
    """Standardized Day-1 game piece contract loaded from JSON."""

    name: str
    shape: str
    dimensions_m: tuple[float, float, float]
    text_prompts: tuple[str, ...]
    hsv_range: HsvRange
    reference_renders: tuple[str, ...]
    scoring_zones: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    schema_version: str = "1.0.0"
    game_year: int | None = None
    game_name: str | None = None

    @property
    def min_dim_m(self) -> float:
        return min(self.dimensions_m)

    @property
    def max_dim_m(self) -> float:
        return max(self.dimensions_m)

    @property
    def nominal_diameter_m(self) -> float:
        """Average of the two larger extents for rough projected-size checks."""
        ordered = sorted(self.dimensions_m)
        return 0.5 * (ordered[1] + ordered[2])

    def resolve_reference_renders(self, base_dir: str | Path | None = None) -> list[Path]:
        """Resolve workspace-relative ``reference_renders`` paths."""
        root = Path(base_dir) if base_dir is not None else Path.cwd()
        resolved: list[Path] = []
        for rel in self.reference_renders:
            p = Path(rel)
            resolved.append(p if p.is_absolute() else (root / p))
        return resolved

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GamePieceContract":
        required = (
            "name",
            "shape",
            "dimensions_m",
            "text_prompts",
            "hsv_range",
            "reference_renders",
            "scoring_zones",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"game_piece.json missing required fields: {', '.join(missing)}")

        name = str(data["name"]).strip()
        if not name:
            raise ValueError("game_piece.json 'name' must be a non-empty string.")

        shape = str(data["shape"]).strip().lower()
        dims_raw = data["dimensions_m"]
        if not isinstance(dims_raw, (list, tuple)) or len(dims_raw) != 3:
            raise ValueError("game_piece.json 'dimensions_m' must be a 3-element list.")
        dims = tuple(float(v) for v in dims_raw)
        if any(v <= 0 for v in dims):
            raise ValueError("game_piece.json 'dimensions_m' values must all be > 0.")

        prompts_raw = data["text_prompts"]
        if not isinstance(prompts_raw, (list, tuple)) or len(prompts_raw) == 0:
            raise ValueError("game_piece.json 'text_prompts' must be a non-empty list.")
        prompts = tuple(str(p).strip() for p in prompts_raw if str(p).strip())
        if not prompts:
            raise ValueError("game_piece.json 'text_prompts' must contain non-empty strings.")

        renders_raw = data["reference_renders"]
        if not isinstance(renders_raw, (list, tuple)) or len(renders_raw) == 0:
            raise ValueError("game_piece.json 'reference_renders' must be a non-empty list.")
        renders = tuple(str(r).strip() for r in renders_raw if str(r).strip())

        zones_raw = data["scoring_zones"]
        if not isinstance(zones_raw, list):
            raise ValueError("game_piece.json 'scoring_zones' must be a list.")

        return cls(
            name=name,
            shape=shape,
            dimensions_m=dims,  # type: ignore[arg-type]
            text_prompts=prompts,
            hsv_range=HsvRange.from_dict(data["hsv_range"]),
            reference_renders=renders,
            scoring_zones=tuple(dict(z) for z in zones_raw),
            schema_version=str(data.get("schema_version", "1.0.0")),
            game_year=int(data["game_year"]) if data.get("game_year") is not None else None,
            game_name=str(data["game_name"]) if data.get("game_name") is not None else None,
        )


def load_game_piece_config(path: str | Path = "contracts/game_piece.json") -> GamePieceContract:
    """Read and validate a ``game_piece.json`` contract file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Game piece contract not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {p}, got {type(data).__name__}.")
    return GamePieceContract.from_dict(data)
