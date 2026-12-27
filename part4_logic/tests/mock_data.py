"""Mock fixture generator for Part 4 tests (lives inside part4_logic/tests/ per workspace rules)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from part4_logic.models import ActiveWindow, PieceObs, RobotObs


def generate_mock_match() -> tuple[
    str,
    list[RobotObs],
    list[PieceObs],
    list[ActiveWindow],
    dict[str, Any],
]:
    """Generate a deterministic mock match covering all Part 4 code paths.

    Scenarios:
      - Piece 101 (auto, blue 254): held for 4 frames -> released -> directly enters blue_hub_top_opening -> SCORE (auto, +1).
      - Piece 102 (teleop, blue 254): newly launched projectile (no prior hold!) attributed to 254 at tracklet start,
        with parabolic arc heading straight into blue_hub_top_opening before disappearing -> SCORE via ballistic fit (teleop, +1).
      - Piece 103 (teleop, red 1678): held for 4 frames -> released -> flies wide away from red_hub -> MISS.
      - Piece 104 (teleop, red 1678): held for 3 frames -> enters red_hub_top_opening during INACTIVE window -> score_inactive (scored=0).
      - Piece 105 (teleop, red 1678): held for 3 frames -> placed directly into red_hub_top_opening during ACTIVE window -> SCORE (teleop, +1).
    """
    match_key = "2026mock_qm1"
    robots: list[RobotObs] = []
    pieces: list[PieceObs] = []

    def add_robot(frame: int, t: float, period: str, tid: int, team: int, alliance: str, x_m: float, y_m: float, bbox: tuple[float, float, float, float]):
        robots.append(
            RobotObs(
                frame=frame,
                match_time_s=t,
                period=period,
                track_id=tid,
                team_number=team,
                alliance=alliance,
                bbox_xyxy=bbox,
                x_m=x_m,
                y_m=y_m,
                confidence=0.95,
            )
        )

    def add_piece(frame: int, t: float, pid: int, x_m: float, y_m: float, px: float, py: float, z_m: float | None = None):
        pieces.append(
            PieceObs(
                frame=frame,
                match_time_s=t,
                piece_track_id=pid,
                bbox_xyxy=(px - 10, py - 10, px + 10, py + 10),
                center_xy=(px, py),
                x_m=x_m,
                y_m=y_m,
                confidence=0.90,
                source_mode="detector",
                z_m=z_m,
            )
        )

    # --- Piece 101: Blue 254 sustained hold -> release -> direct active zone hit (AUTO) ---
    for i in range(10):
        f = i
        t = round(i * 0.1, 2)
        add_robot(f, t, "auto", 1, 254, "blue", 3.0, 4.0, (100, 100, 200, 200))
        if i < 4:
            # Held inside blue robot bbox
            add_piece(f, t, 101, 3.05, 4.02, 150, 150, z_m=0.6)
        elif i < 7:
            # Clearly in flight outside expanded robot bbox toward blue hub (4.62, 4.035, 1.83)
            frac = (i - 3) / 4.0
            add_piece(f, t, 101, 3.35 + 1.05 * frac, 4.03, 255 + 30 * (i - 4), 130 - 10 * (i - 4), z_m=1.2 + 0.5 * frac)
        else:
            # Entered blue hub top opening!
            add_piece(f, t, 101, 4.62, 4.035, 360, 90, z_m=1.83)

    # --- Piece 102: Blue 254 newly launched projectile -> parabolic fit score (TELEOP) ---
    # Appears for the first time just outside robot 254's expanded bbox, flies on a clean arc toward blue_hub (4.62, 4.035, 1.83)
    for k in range(5):
        f = 200 + k
        t = round(20.0 + k * 0.05, 3)
        add_robot(f, t, "teleop", 1, 254, "blue", 2.8, 4.0, (100, 100, 200, 200))
        tau = k * 0.05
        # True ballistic trajectory: reaches (4.62, 4.035, 1.83) at tau ~= 0.55s
        x = 3.10 + 2.75 * tau
        y = 4.035
        z = 0.70 + 4.75 * tau - 4.905 * (tau * tau)
        add_piece(f, t, 102, x, y, 255 + k * 24, 130 - k * 10, z_m=z)

    # --- Piece 103: Red 1678 hold -> release -> MISS (TELEOP) ---
    for i in range(18):
        f = 300 + i
        t = round(30.0 + i * 0.1, 2)
        add_robot(f, t, "teleop", 2, 1678, "red", 10.5, 4.0, (600, 100, 700, 200))
        if i < 4:
            add_piece(f, t, 103, 10.52, 4.0, 650, 150, z_m=0.5)
        else:
            # Flies wide in -Y away from red hub (11.92, 4.035)
            dt = (i - 3) * 0.1
            add_piece(f, t, 103, 10.52 + 0.5 * dt, 4.0 - 2.5 * dt, 650 + 15 * dt, 150 + 25 * dt, z_m=0.8)

    # --- Piece 104: Red 1678 enters red_hub during INACTIVE window (TELEOP) ---
    for i in range(6):
        f = 400 + i
        t = round(40.0 + i * 0.1, 2)
        add_robot(f, t, "teleop", 2, 1678, "red", 11.7, 4.0, (600, 100, 700, 200))
        if i < 3:
            add_piece(f, t, 104, 11.72, 4.02, 650, 150, z_m=1.75)
        else:
            add_piece(f, t, 104, 11.92, 4.035, 680, 120, z_m=1.83)

    # --- Piece 105: Red 1678 enters red_hub during ACTIVE window (TELEOP) ---
    for i in range(6):
        f = 600 + i
        t = round(60.0 + i * 0.1, 2)
        add_robot(f, t, "teleop", 2, 1678, "red", 11.7, 4.0, (600, 100, 700, 200))
        if i < 3:
            add_piece(f, t, 105, 11.72, 4.02, 650, 150, z_m=1.75)
        else:
            add_piece(f, t, 105, 11.92, 4.035, 680, 120, z_m=1.83)

    # Active windows: Blue active entire match; Red inactive during [35, 50]s, active otherwise
    active_windows = [
        ActiveWindow(start_s=0.0, end_s=150.0, alliance="blue", active=True),
        ActiveWindow(start_s=0.0, end_s=34.99, alliance="red", active=True),
        ActiveWindow(start_s=35.0, end_s=50.0, alliance="red", active=False),
        ActiveWindow(start_s=50.01, end_s=150.0, alliance="red", active=True),
    ]

    # Official mock TBA JSON (intentionally slightly different for red teleop to test error % math)
    mock_tba = {
        "key": match_key,
        "comp_level": "qm",
        "match_number": 1,
        "score_breakdown": {
            "blue": {"autoFuelCount": 1, "teleopFuelCount": 1},
            "red": {"autoFuelCount": 0, "teleopFuelCount": 2},
        },
    }
    return match_key, robots, pieces, active_windows, mock_tba


def write_mock_fixtures(out_dir: Path) -> dict[str, Path]:
    """Write robots.mock.jsonl, pieces.mock.jsonl, and mock_tba_match.json to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _, robots, pieces, _windows, mock_tba = generate_mock_match()

    robots_path = out_dir / "robots.mock.jsonl"
    pieces_path = out_dir / "pieces.mock.jsonl"
    tba_path = out_dir / "mock_tba_match.json"

    robots_path.write_text(
        "\n".join(json.dumps(r.__dict__) for r in robots) + "\n",
        encoding="utf-8",
    )
    pieces_path.write_text(
        "\n".join(json.dumps(p.__dict__) for p in pieces) + "\n",
        encoding="utf-8",
    )
    tba_path.write_text(json.dumps(mock_tba, indent=2) + "\n", encoding="utf-8")
    return {"robots": robots_path, "pieces": pieces_path, "tba": tba_path}


if __name__ == "__main__":
    paths = write_mock_fixtures(Path(__file__).resolve().parent)
    print(f"Wrote mock fixtures: {paths}")
