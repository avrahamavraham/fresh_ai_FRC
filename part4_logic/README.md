# Part 4 — Deterministic Scouting Logic, SQLite & TBA Validation

100% deterministic, zero-ML, CPU-only Python stdlib module that consumes standardized robot/piece tracking JSONL streams plus [`contracts/game_piece.json`](../contracts/game_piece.json) to produce possession events, active-window-gated scoring vs. miss decisions, a queryable `scout.db` SQLite database, CSV exports, and official TBA API v3 validation reports.

## Files

- `models.py` — Dataclasses & JSON/JSONL loaders for `GamePieceConfig`, `ScoringZone`, `RobotObs`, `PieceObs`, `ActiveWindow`, and `MatchEvent`.
- `physics.py` — Pure-stdlib geometry helpers (expanded bbox overlap/IoA, distance-to-bbox, box/cylinder containment) and least-squares ballistic trajectory fit (linear XY + quadratic Z parabola).
- `state_machine.py` — `MatchProcessor` implementing:
  - Consecutive-frame possession attribution (`pickup`) inside an expanded robot bounding box.
  - Tracklet-start launch attribution (`shot_launched`) to the nearest robot bounding box.
  - `possessed_by(team) -> released/in_flight -> entered_scoring_zone` state machine supporting direct zone overlap (placed/entered pieces) and ballistic extrapolation (aerial shots that leave frame).
  - Match-time / TBA schedule active-window gating (`score` with `scored=1` vs. `score_inactive` with `scored=0`).
- `db.py` — `ScoutDatabase` (`scout.db`) with `matches`, `robot_positions`, and `events` tables, per-alliance/period score aggregation, and CSV export (`export_events_csv`).
- `validate_tba.py` — Fetches `/match/{key}` `score_breakdown` from TBA API v3 (or loads `--mock-json` offline) and prints per-alliance and per-period (`auto`, `teleop`, `total`) error %.
- `tests/mock_data.py` — Deterministic mock fixture generator (placed inside `part4_logic/tests/` since `contracts/robots.example.jsonl` is not created yet; `contracts/pieces.example.jsonl` is validated by the test suite).
- `tests/test_part4_logic.py` — Stdlib `unittest` suite covering possession, launch attribution, parabolic scoring, misses, inactive-window gating, SQLite writes, CSV export, and TBA diff calculation.

## Run Unit Tests (CPU-only, zero extra installs)

```bash
python -m unittest part4_logic.tests.test_part4_logic -v
```

## Generate Mock Fixtures & Validate Offline

```bash
python -m part4_logic.tests.mock_data
python -m part4_logic.validate_tba \
  --db scout.db \
  --match-key 2026mock_qm1 \
  --mock-json part4_logic/tests/mock_tba_match.json
```

## Validate Against Live TBA API v3

```bash
export TBA_API_KEY="your_tba_read_key"
python -m part4_logic.validate_tba \
  --db scout.db \
  --match-key 2026myevent_qm1 \
  --auto-key autoFuelCount \
  --teleop-key teleopFuelCount
```
