# AGENT.md

Guidelines for AI coding agents working in `frcFrashAIscouting`.

## Project Mission

Build and maintain a modular, Day-1 adaptable automated scouting pipeline for FRC match video. All modules communicate through strict, versioned contracts under [`contracts/`](contracts/) so switching games for a new FRC season only requires replacing `contracts/game_piece.json` (plus reference renders and optional trained weights).

## Critical Environment Constraints

- **Never install `torch`, `ultralytics`, `supervision`, or Blender locally.** This is a CPU-only local development environment. GPU workloads (Blender synthetic rendering, YOLOE-26 / YOLO inference, ByteTrack via `supervision`) belong exclusively on **Google Colab or Kaggle T4 GPU**.
- **Keep core logic and tests zero-dependency (Python stdlib only):**
  - `part1_cad/schema_validator.py` and `part1_cad/test_schema.py` must stay stdlib-only.
  - `part3_pieces/tests/test_part3.py` and core helpers (`config.py`, `homography.py`, `tiling.py`, `schema.py`, `tracker.py`) must stay runnable with stdlib only.
  - All of `part4_logic/` must stay 100% deterministic, zero-ML, CPU-only stdlib.
- Respect separate dependency manifests:
  - `part1_cad/requirements.txt` — lightweight CPU CAD extraction (`numpy`, `trimesh`, `Pillow`).
  - `part3_pieces/requirements-cpu.txt` — optional local CPU classical CV (`numpy`, `opencv-python-headless`).
  - `part3_pieces/requirements-gpu.txt` — Colab/Kaggle T4 GPU only.

## Architecture & Data Contracts

All cross-module data flows through [`contracts/`](contracts/):

1. **`contracts/game_piece.schema.json` & `contracts/game_piece.json`**
   - Required fields: `name`, `shape`, `dimensions_m` (`[x, y, z]` meters), `text_prompts` (2–3 short prompts), `hsv_range` (`low`/`high` OpenCV HSV where H is `0..179`, S/V are `0..255`), `reference_renders` (list of `.png` paths), `scoring_zones` (`box` with `center_m` + `size_m`, or `cylinder` with `center_m` + `radius_m` + `height_m` in field meters).
   - Anytime you modify `contracts/game_piece.json` or its schema, run `python part1_cad/schema_validator.py contracts/game_piece.json` and `part1_cad/test_schema.py`.
2. **`pieces.jsonl` (output of `part3_pieces`, input to `part4_logic`)**
   - Example: [`contracts/pieces.example.jsonl`](contracts/pieces.example.jsonl).
   - Fields: `frame`, `match_time_s`, `piece_track_id`, `bbox_xyxy`, `center_xy`, `x_m`, `y_m`, `confidence`, `source_mode` (`zero-shot`, `yolo`, `zero-shot+cv`, `yolo+cv`, `cv-fallback`, or `cv`). Optional `z_m` is accepted by `part4_logic.models.PieceObs`.
3. **`robots.jsonl` (input to `part4_logic`, producer not yet in repo)**
   - Expected by `part4_logic.models.RobotObs`: `frame`, `match_time_s`, `period`, `track_id`, `team_number`, `alliance`, `bbox_xyxy`, `x_m`, `y_m`, `confidence`.
   - `contracts/robots.example.jsonl` does not exist yet; mock fixtures live in `part4_logic/tests/mock_data.py`.

## Repository Map

- `part1_cad/`
  - `extract_game_piece.py` — Extracts bounds, shape heuristic, HSV range, prompts, and `front.png`/`side.png`/`iso.png` renders from `.stl`/`.obj`/`.glb`.
  - `render_synthetic_blender.py` — Standalone headless Blender (`bpy`) script for Colab/Kaggle T4 GPU.
  - `schema_validator.py` — Zero-dependency validator for `contracts/game_piece.json`.
  - `test_schema.py` — Unit tests for schema validation, HSV helpers, shape heuristics, and YOLO bbox projection.
- `part3_pieces/`
  - `config.py`, `homography.py`, `tiling.py`, `schema.py`, `tracker.py` — Stdlib-safe config, pixel↔field homography, tiled NMS, `pieces.jsonl` I/O, and tracking (`VelocityKalmanTracker` + `ByteTrackAdapter`).
  - `cv_filter.py` — HSV masking (supports hue wrap-around `low[0] > high[0]` for red pieces), median background subtraction, and expected pixel-size filtering.
  - `detectors.py` — Pluggable `zero-shot` (YOLOE-26), tiled `yolo`, and `cv` backends.
  - `pipeline.py`, `colab_detect_pieces.py`, `colab_detect_pieces.ipynb` — CLI and turnkey Colab/Kaggle entrypoints.
- `part4_logic/`
  - `models.py` — Frozen dataclasses and JSON/JSONL loaders.
  - `physics.py` — Geometry helpers and least-squares ballistic trajectory fitting (linear XY + quadratic Z).
  - `state_machine.py` — `MatchProcessor` (`pickup`, `shot_launched`, `score`, `score_inactive`, misses, active-window gating).
  - `db.py` — `ScoutDatabase` (SQLite `scout.db` + CSV export).
  - `validate_tba.py` — Compares `scout.db` against TBA API v3 (or offline `--mock-json`).

## Verification Commands

Run the relevant stdlib test suites after every change:

```bash
# Part 1 — schema & geometry helpers
python part1_cad/schema_validator.py contracts/game_piece.json
python -m unittest part1_cad/test_schema.py -v

# Part 3 — piece detection helpers, tiling, CV math, tracking, schema
python -m unittest discover -s part3_pieces/tests -v

# Part 4 — state machine, physics, SQLite, CSV export, TBA diff
python -m unittest part4_logic.tests.test_part4_logic -v
```

Note: On Windows, if `python` is unavailable or points to a Windows Store alias, check the installed interpreter (e.g., `py -3` or the active venv).

## Conventions & Rules

- **Game-agnostic design:** Never hardcode game-piece colors, sizes, or scoring coordinates in Python modules. Read them from `contracts/game_piece.json`.
- **Contract-first changes:** Keep `part3_pieces/schema.py`, `part4_logic/models.py`, and `contracts/` aligned. If you add/rename a field in `pieces.jsonl` or `game_piece.json`, update the schema, loaders, examples, and tests together.
- **Keep GPU imports lazy:** Import `ultralytics`, `supervision`, `torch`, or `bpy` only inside the functions/classes that actually run on Colab/Kaggle, never at module top level of shared modules.
- **Preserve HSV hue wrap-around:** OpenCV hue is `0..179`. When `low[0] > high[0]` (e.g., red game pieces), keep wrap-around handling intact.
- **Preserve deterministic offline testing:** Avoid adding network calls or non-deterministic randomness to unit tests; use mocks/fixtures (like `part4_logic/tests/mock_data.py`).
- **Keep docs accurate:** Update the relevant module `README.md` (and root `README.md` if architecture or commands change) when adding new modes, flags, or modules.
