"""Zero-dependency validator for contracts/game_piece.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

VALID_SHAPES = {"sphere", "cylinder", "torus", "cube", "box", "cone", "custom"}
VALID_ZONE_TYPES = {"box", "cylinder"}
VALID_ALLIANCES = {"blue", "red", "both", "neutral"}
REQUIRED_KEYS = (
    "name",
    "shape",
    "dimensions_m",
    "text_prompts",
    "hsv_range",
    "reference_renders",
    "scoring_zones",
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_positive_vec3(value: Any, field: str, errors: list[str]) -> None:
    if not isinstance(value, list) or len(value) != 3:
        errors.append(f"{field}: must be a list of 3 positive numbers")
        return
    for i, item in enumerate(value):
        if not _is_number(item) or item <= 0:
            errors.append(f"{field}[{i}]: must be > 0, got {item!r}")


def _validate_vec3(value: Any, field: str, errors: list[str]) -> None:
    if not isinstance(value, list) or len(value) != 3:
        errors.append(f"{field}: must be a list of 3 numbers")
        return
    for i, item in enumerate(value):
        if not _is_number(item):
            errors.append(f"{field}[{i}]: must be a number, got {item!r}")


def validate_game_piece(config: Any) -> list[str]:
    """Validate a game_piece.json dict and return a list of human-readable errors."""
    errors: list[str] = []

    if not isinstance(config, dict):
        return ["root: must be a JSON object"]

    for key in REQUIRED_KEYS:
        if key not in config:
            errors.append(f"missing required key: {key!r}")

    name = config.get("name")
    if "name" in config and (not isinstance(name, str) or not name.strip()):
        errors.append("name: must be a non-empty string")

    shape = config.get("shape")
    if "shape" in config and shape not in VALID_SHAPES:
        errors.append(f"shape: must be one of {sorted(VALID_SHAPES)}, got {shape!r}")

    if "dimensions_m" in config:
        _validate_positive_vec3(config["dimensions_m"], "dimensions_m", errors)

    prompts = config.get("text_prompts")
    if "text_prompts" in config:
        if not isinstance(prompts, list) or not (2 <= len(prompts) <= 3):
            errors.append("text_prompts: must be a list of 2 to 3 short strings")
        else:
            for i, p in enumerate(prompts):
                if not isinstance(p, str) or not (2 <= len(p.strip()) <= 64):
                    errors.append(
                        f"text_prompts[{i}]: must be a string between 2 and 64 chars, got {p!r}"
                    )

    hsv = config.get("hsv_range")
    if "hsv_range" in config:
        if not isinstance(hsv, dict):
            errors.append("hsv_range: must be an object with 'low' and 'high'")
        else:
            low = hsv.get("low")
            high = hsv.get("high")
            extra_keys = set(hsv.keys()) - {"low", "high"}
            if extra_keys:
                errors.append(f"hsv_range: unexpected keys {sorted(extra_keys)}")
            maxima = (179, 255, 255)
            labels = ("H", "S", "V")
            valid_bounds = True
            for bound_name, bound in (("low", low), ("high", high)):
                if not isinstance(bound, list) or len(bound) != 3:
                    errors.append(f"hsv_range.{bound_name}: must be a list of 3 integers")
                    valid_bounds = False
                    continue
                for i, val in enumerate(bound):
                    if not _is_int(val) or not (0 <= val <= maxima[i]):
                        errors.append(
                            f"hsv_range.{bound_name}[{i}] ({labels[i]}): "
                            f"must be int in [0, {maxima[i]}], got {val!r}"
                        )
                        valid_bounds = False
            if valid_bounds and isinstance(low, list) and isinstance(high, list):
                # Allow H wrap-around (low[0] > high[0]) for red objects,
                # but S and V must always satisfy low <= high.
                for i in (1, 2):
                    if low[i] > high[i]:
                        errors.append(
                            f"hsv_range: low[{i}] ({low[i]}) must be <= high[{i}] ({high[i]})"
                        )

    renders = config.get("reference_renders")
    if "reference_renders" in config:
        if not isinstance(renders, list) or len(renders) < 1:
            errors.append("reference_renders: must be a non-empty list of PNG paths")
        else:
            for i, path in enumerate(renders):
                if not isinstance(path, str) or not path.lower().endswith(".png"):
                    errors.append(
                        f"reference_renders[{i}]: must be a string ending with '.png', got {path!r}"
                    )

    zones = config.get("scoring_zones")
    if "scoring_zones" in config:
        if not isinstance(zones, list):
            errors.append("scoring_zones: must be a list of zone objects")
        else:
            for i, zone in enumerate(zones):
                prefix = f"scoring_zones[{i}]"
                if not isinstance(zone, dict):
                    errors.append(f"{prefix}: must be an object")
                    continue
                zname = zone.get("name")
                if not isinstance(zname, str) or not zname.strip():
                    errors.append(f"{prefix}.name: must be a non-empty string")
                if "alliance" in zone and zone["alliance"] not in VALID_ALLIANCES:
                    errors.append(
                        f"{prefix}.alliance: must be one of {sorted(VALID_ALLIANCES)}"
                    )
                if "points" in zone and (not _is_number(zone["points"]) or zone["points"] < 0):
                    errors.append(f"{prefix}.points: must be a number >= 0")

                ztype = zone.get("type")
                if ztype not in VALID_ZONE_TYPES:
                    errors.append(
                        f"{prefix}.type: must be one of {sorted(VALID_ZONE_TYPES)}, got {ztype!r}"
                    )
                    continue

                _validate_vec3(zone.get("center_m"), f"{prefix}.center_m", errors)
                if ztype == "box":
                    _validate_positive_vec3(zone.get("size_m"), f"{prefix}.size_m", errors)
                elif ztype == "cylinder":
                    radius = zone.get("radius_m")
                    height = zone.get("height_m")
                    if not _is_number(radius) or radius <= 0:
                        errors.append(f"{prefix}.radius_m: must be > 0, got {radius!r}")
                    if not _is_number(height) or height <= 0:
                        errors.append(f"{prefix}.height_m: must be > 0, got {height!r}")

    return errors


def load_and_validate(path: str | Path) -> list[str]:
    """Load a JSON file from disk and validate it against the game_piece contract."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_game_piece(data)


def main(argv: list[str] | None = None) -> int:
    target = Path(argv[0]) if argv else Path("contracts/game_piece.json")
    errors = load_and_validate(target)
    if errors:
        print(f"INVALID {target}:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(f"VALID {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
