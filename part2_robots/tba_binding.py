"""TBA API v3 ``/match/{key}`` lookup and station-order tracklet-to-team binding.

Uses only Python stdlib (``urllib.request``, ``itertools``) so tests and local
post-processing run completely offline with zero third-party dependencies.
"""

from __future__ import annotations

import itertools
import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

TBA_BASE_URL = "https://www.thebluealliance.com/api/v3"


@dataclass(frozen=True)
class TBAMatchRoster:
    """Team numbers for a match in exact driver-station order (1, 2, 3)."""

    match_key: str
    red_teams: tuple[int, int, int]
    blue_teams: tuple[int, int, int]

    def teams_for_alliance(self, alliance: str) -> tuple[int, int, int]:
        side = alliance.lower()
        if side == "red":
            return self.red_teams
        if side == "blue":
            return self.blue_teams
        raise ValueError(f"Alliance must be 'red' or 'blue', got {alliance!r}.")


def _strip_team_key(team_key: str) -> int:
    s = str(team_key).strip().lower()
    if s.startswith("frc"):
        s = s[3:]
    return int(s)


def parse_tba_match_json(data: Mapping[str, Any]) -> TBAMatchRoster:
    """Parse a TBA API v3 ``/match/{key}`` JSON response into a ``TBAMatchRoster``."""
    match_key = str(data.get("key", "unknown"))
    alliances = data.get("alliances")
    if not isinstance(alliances, Mapping):
        raise ValueError("TBA match JSON missing 'alliances' object.")

    red_raw = alliances.get("red", {}).get("team_keys", [])
    blue_raw = alliances.get("blue", {}).get("team_keys", [])
    if len(red_raw) != 3 or len(blue_raw) != 3:
        raise ValueError(
            f"Expected 3 team_keys per alliance, got red={len(red_raw)}, blue={len(blue_raw)}."
        )

    red = tuple(_strip_team_key(k) for k in red_raw)
    blue = tuple(_strip_team_key(k) for k in blue_raw)
    return TBAMatchRoster(
        match_key=match_key,
        red_teams=(red[0], red[1], red[2]),
        blue_teams=(blue[0], blue[1], blue[2]),
    )


def fetch_tba_match_roster(
    match_key: str,
    api_key: str | None = None,
    timeout_s: float = 10.0,
) -> TBAMatchRoster:
    """Fetch alliance team numbers and station order from TBA API v3 ``/match/{key}``."""
    token = api_key or os.environ.get("TBA_API_KEY")
    if not token:
        raise RuntimeError(
            "TBA API key required. Set TBA_API_KEY env var or pass api_key explicitly."
        )
    url = f"{TBA_BASE_URL}/match/{match_key}"
    req = urllib.request.Request(
        url,
        headers={
            "X-TBA-Auth-Key": token,
            "User-Agent": "frcFrashAIscouting/part2_robots",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return parse_tba_match_json(payload)


def default_station_anchors_y(
    field_width_m: float = 8.21,
    descending: bool = True,
) -> tuple[float, float, float]:
    """Return nominal Y positions (meters) for driver stations 1, 2, and 3.

    Default ``descending=True`` corresponds to station 1 at high Y (top of a
    standard broadcast view) down to station 3 at low Y (near camera side).
    """
    thirds = (field_width_m * 5.0 / 6.0, field_width_m * 0.5, field_width_m / 6.0)
    return thirds if descending else (thirds[2], thirds[1], thirds[0])


def _bind_single_alliance(
    tracklets: Sequence[tuple[int, float, float]],
    teams: tuple[int, int, int],
    station_y_m: tuple[float, float, float],
) -> dict[int, int]:
    """Assign tracklets ``(track_id, x_m, y_m)`` to ``teams`` by minimizing total |y - station_y|."""
    if not tracklets:
        return {}

    # If more than 3 tracklets appear early, bind the 3 longest/first-supplied (caller sorts).
    chosen = list(tracklets[:3])
    best_cost = float("inf")
    best_perm: tuple[int, ...] = ()

    for perm in itertools.permutations(range(len(teams)), len(chosen)):
        cost = sum(
            abs(chosen[i][2] - station_y_m[station_idx])
            for i, station_idx in enumerate(perm)
        )
        if cost < best_cost:
            best_cost = cost
            best_perm = perm

    return {chosen[i][0]: teams[station_idx] for i, station_idx in enumerate(best_perm)}


def bind_tracklets_to_teams(
    tracklet_starts: Sequence[dict[str, Any]],
    roster: TBAMatchRoster,
    field_width_m: float = 8.21,
    blue_stations_descending: bool = True,
    red_stations_descending: bool = False,
) -> dict[int, int]:
    """Map ByteTrack ``track_id`` values to TBA FRC ``team_number`` values.

    Each item in ``tracklet_starts`` must contain:
    - ``track_id`` (int)
    - ``alliance`` (``'red'`` or ``'blue'``)
    - ``x_m`` (float) — field X position near start of match
    - ``y_m`` (float) — field Y position near start of match

    Optionally include ``obs_count`` (int) to prefer more persistent tracklets
    when more than 3 candidates exist for an alliance.
    """
    by_alliance: dict[str, list[dict[str, Any]]] = {"red": [], "blue": []}
    for item in tracklet_starts:
        side = str(item.get("alliance", "unknown")).lower()
        if side in by_alliance:
            by_alliance[side].append(item)

    mapping: dict[int, int] = {}
    for side, descending in (
        ("blue", blue_stations_descending),
        ("red", red_stations_descending),
    ):
        items = sorted(
            by_alliance[side],
            key=lambda d: (-int(d.get("obs_count", 0)), int(d["track_id"])),
        )
        tuples = [(int(d["track_id"]), float(d["x_m"]), float(d["y_m"])) for d in items]
        anchors = default_station_anchors_y(field_width_m=field_width_m, descending=descending)
        mapping.update(_bind_single_alliance(tuples, roster.teams_for_alliance(side), anchors))

    return mapping
