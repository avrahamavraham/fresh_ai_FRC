"""Offline TBA event schedule caching for reliable live-event scouting.

Fetches ``/event/{event_key}/matches/simple`` once before matches begin and
saves team rosters in driver-station order so live scouting keeps working even
when venue internet drops.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from part2_robots.tba_binding import TBAMatchRoster, _strip_team_key

TBA_BASE_URL = "https://www.thebluealliance.com/api/v3"


@dataclass(frozen=True)
class ScheduleCache:
    """In-memory lookup of match_key -> TBAMatchRoster."""

    event_key: str
    matches: dict[str, TBAMatchRoster]

    def get_roster(self, match_key: str) -> TBAMatchRoster | None:
        return self.matches.get(match_key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_key": self.event_key,
            "matches": {
                key: {
                    "red": list(roster.red_teams),
                    "blue": list(roster.blue_teams),
                }
                for key, roster in sorted(self.matches.items())
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ScheduleCache":
        event_key = str(data.get("event_key", "unknown"))
        raw_matches = data.get("matches", {})
        parsed: dict[str, TBAMatchRoster] = {}
        for match_key, entry in raw_matches.items():
            red = tuple(int(t) for t in entry["red"])
            blue = tuple(int(t) for t in entry["blue"])
            if len(red) != 3 or len(blue) != 3:
                continue
            parsed[str(match_key)] = TBAMatchRoster(
                match_key=str(match_key),
                red_teams=(red[0], red[1], red[2]),
                blue_teams=(blue[0], blue[1], blue[2]),
            )
        return cls(event_key=event_key, matches=parsed)


def parse_tba_event_matches_simple(event_key: str, payload: list[Mapping[str, Any]]) -> ScheduleCache:
    """Parse TBA ``/event/{event_key}/matches/simple`` JSON list into a ScheduleCache."""
    matches: dict[str, TBAMatchRoster] = {}
    for item in payload:
        match_key = str(item.get("key", ""))
        alliances = item.get("alliances", {})
        if not match_key or not isinstance(alliances, Mapping):
            continue
        red_raw = alliances.get("red", {}).get("team_keys", [])
        blue_raw = alliances.get("blue", {}).get("team_keys", [])
        if len(red_raw) != 3 or len(blue_raw) != 3:
            continue
        red = tuple(_strip_team_key(k) for k in red_raw)
        blue = tuple(_strip_team_key(k) for k in blue_raw)
        matches[match_key] = TBAMatchRoster(
            match_key=match_key,
            red_teams=(red[0], red[1], red[2]),
            blue_teams=(blue[0], blue[1], blue[2]),
        )
    return ScheduleCache(event_key=event_key, matches=matches)


def fetch_event_schedule(
    event_key: str,
    api_key: str | None = None,
    timeout_s: float = 15.0,
) -> ScheduleCache:
    """Fetch all match rosters for an event from TBA API v3."""
    token = api_key or os.environ.get("TBA_API_KEY")
    if not token:
        raise RuntimeError(
            "TBA API key missing. Pass --api-key or set the TBA_API_KEY environment variable."
        )
    url = f"{TBA_BASE_URL}/event/{event_key}/matches/simple"
    req = urllib.request.Request(
        url,
        headers={
            "X-TBA-Auth-Key": token,
            "User-Agent": "frcFrashAIscouting/part5_live",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return parse_tba_event_matches_simple(event_key, payload)


def save_schedule_cache(cache: ScheduleCache, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cache.to_dict(), indent=2), encoding="utf-8")
    return out


def load_schedule_cache(path: str | Path) -> ScheduleCache:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ScheduleCache.from_dict(data)
