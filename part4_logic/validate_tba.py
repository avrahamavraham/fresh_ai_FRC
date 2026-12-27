"""Compare scout.db summed per-alliance scores against official TBA API v3 score_breakdown.

Supports live TBA API v3 (`--api-key` or `TBA_API_KEY` env var) and offline `--mock-json`.

Example (offline):
    python -m part4_logic.validate_tba \
        --db scout.db \
        --match-key 2026mock_qm1 \
        --mock-json part4_logic/tests/mock_tba_match.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

from part4_logic.db import ScoutDatabase

TBA_BASE_URL = "https://www.thebluealliance.com/api/v3"

# Candidate score_breakdown keys searched in order when --auto-key/--teleop-key aren't given.
DEFAULT_AUTO_KEYS = ("autoFuelCount", "autoScoredCount", "autoScoreCount", "autoPoints")
DEFAULT_TELEOP_KEYS = ("teleopFuelCount", "teleopScoredCount", "teleopScoreCount", "teleopPoints")


def fetch_tba_match(match_key: str, api_key: str | None = None, timeout_s: float = 15.0) -> dict[str, Any]:
    """Fetch /match/{match_key} JSON from The Blue Alliance API v3."""
    key = api_key or os.environ.get("TBA_API_KEY")
    if not key:
        raise RuntimeError(
            "TBA API key missing. Pass --api-key, set TBA_API_KEY, or use --mock-json for offline mode."
        )
    url = f"{TBA_BASE_URL}/match/{match_key}"
    req = urllib.request.Request(
        url,
        headers={
            "X-TBA-Auth-Key": key,
            "User-Agent": "frc-auto-scouting-part4/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _pick_metric(breakdown: dict[str, Any], explicit_key: str | None, fallbacks: tuple[str, ...]) -> tuple[str, float]:
    if explicit_key is not None:
        if explicit_key not in breakdown:
            raise KeyError(f"Key {explicit_key!r} not found in score_breakdown: {sorted(breakdown.keys())}")
        return explicit_key, float(breakdown[explicit_key])
    for key in fallbacks:
        if key in breakdown and isinstance(breakdown[key], (int, float)):
            return key, float(breakdown[key])
    raise KeyError(
        f"No matching count key found in score_breakdown. Tried {fallbacks}; "
        f"available: {sorted(breakdown.keys())}"
    )


def extract_tba_counts(
    tba_match: dict[str, Any],
    auto_key: str | None = None,
    teleop_key: str | None = None,
) -> dict[str, dict[str, float]]:
    """Extract per-alliance auto/teleop/total counts from TBA score_breakdown."""
    sb = tba_match.get("score_breakdown")
    if not isinstance(sb, dict):
        raise ValueError("TBA match JSON does not contain a 'score_breakdown' object.")

    out: dict[str, dict[str, float]] = {}
    for alliance in ("blue", "red"):
        ab = sb.get(alliance, {})
        if not isinstance(ab, dict):
            raise ValueError(f"score_breakdown[{alliance!r}] is missing or invalid.")
        _, auto_val = _pick_metric(ab, auto_key, DEFAULT_AUTO_KEYS)
        _, teleop_val = _pick_metric(ab, teleop_key, DEFAULT_TELEOP_KEYS)
        out[alliance] = {
            "auto": auto_val,
            "teleop": teleop_val,
            "total": auto_val + teleop_val,
        }
    return out


def pct_error(predicted: float, official: float) -> float:
    """Compute signed-free percentage error. Returns 0.0 when both are 0, 100.0 when official is 0 and pred > 0."""
    diff = abs(predicted - official)
    if official == 0:
        return 0.0 if diff == 0 else 100.0
    return (diff / official) * 100.0


def compare_scores(
    predicted: dict[str, dict[str, int]],
    official: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Compare predicted vs official counts per alliance and per period."""
    alliances: dict[str, dict[str, dict[str, float]]] = {}
    period_totals: dict[str, dict[str, float]] = {
        "auto": {"pred": 0.0, "tba": 0.0},
        "teleop": {"pred": 0.0, "tba": 0.0},
        "total": {"pred": 0.0, "tba": 0.0},
    }

    for alliance in ("blue", "red"):
        p = predicted.get(alliance, {"auto": 0, "teleop": 0, "total": 0})
        o = official.get(alliance, {"auto": 0.0, "teleop": 0.0, "total": 0.0})
        alliances[alliance] = {}
        for period in ("auto", "teleop", "total"):
            pv = float(p.get(period, 0))
            ov = float(o.get(period, 0.0))
            alliances[alliance][period] = {
                "pred": pv,
                "tba": ov,
                "diff": pv - ov,
                "error_pct": round(pct_error(pv, ov), 2),
            }
            period_totals[period]["pred"] += pv
            period_totals[period]["tba"] += ov

    for period in ("auto", "teleop", "total"):
        pv = period_totals[period]["pred"]
        ov = period_totals[period]["tba"]
        period_totals[period]["diff"] = pv - ov
        period_totals[period]["error_pct"] = round(pct_error(pv, ov), 2)

    return {"alliances": alliances, "periods": period_totals}


def format_report(match_key: str, comparison: dict[str, Any]) -> str:
    lines = [f"=== TBA Validation: {match_key} ==="]
    for alliance in ("blue", "red"):
        lines.append(f"  [{alliance.upper()}]")
        for period in ("auto", "teleop", "total"):
            row = comparison["alliances"][alliance][period]
            lines.append(
                f"    {period:6s}: pred={row['pred']:5.0f} | tba={row['tba']:5.0f} "
                f"| diff={row['diff']:+5.0f} | err={row['error_pct']:6.2f}%"
            )
    lines.append("  [MATCH SUMMARY BY PERIOD]")
    for period in ("auto", "teleop", "total"):
        row = comparison["periods"][period]
        lines.append(
            f"    {period:6s}: pred={row['pred']:5.0f} | tba={row['tba']:5.0f} "
            f"| diff={row['diff']:+5.0f} | err={row['error_pct']:6.2f}%"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate scout.db scores against TBA API v3.")
    p.add_argument("--db", type=Path, default=Path("scout.db"))
    p.add_argument("--match-key", required=True)
    p.add_argument("--mock-json", type=Path, default=None, help="Offline TBA /match/{key} JSON file.")
    p.add_argument("--api-key", type=str, default=None, help="TBA API v3 key (or set TBA_API_KEY).")
    p.add_argument("--auto-key", type=str, default=None, help="Explicit score_breakdown auto count key.")
    p.add_argument("--teleop-key", type=str, default=None, help="Explicit score_breakdown teleop count key.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.mock_json:
        tba_match = json.loads(args.mock_json.read_text(encoding="utf-8"))
    else:
        tba_match = fetch_tba_match(args.match_key, api_key=args.api_key)

    official = extract_tba_counts(tba_match, auto_key=args.auto_key, teleop_key=args.teleop_key)
    with ScoutDatabase(args.db) as db:
        predicted = db.get_alliance_period_scores(args.match_key)

    comparison = compare_scores(predicted, official)
    print(format_report(args.match_key, comparison))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
