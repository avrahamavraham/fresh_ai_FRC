# FRC Fresh AI Scouting

A modular, Day-1 adaptable automated scouting pipeline for FIRST Robotics Competition (FRC) match video. Designed around a single game-piece contract so switching to a new season's game only requires replacing [`contracts/game_piece.json`](contracts/game_piece.json) (plus reference renders and optional synthetic-trained weights).

The currently configured season example is **2026 FRC REBUILT** (`fuel` — AndyMark `am-5801`, 5.91 in yellow foam ball).

## Pipeline Overview

```text
Kickoff CAD (.stl/.obj/.glb)
        │
        ▼
[part1_cad] ──► contracts/game_piece.json + reference_renders/*.png
        │
        └──► (Colab/Kaggle T4) Headless Blender ──► synthetic_dataset/ (YOLO)
                                                          │
1080p Match Video                                         ▼
        ├──► [part2_robots] (Colab/Kaggle T4) ──► robots.jsonl
        └──► [part3_pieces] (Colab/Kaggle T4) ──► pieces.jsonl
                                                          │
                                                          ▼
                                             [part4_logic] (CPU, stdlib)
                                               ├──► scout.db (SQLite)
                                               ├──► events.csv
                                               └──► TBA API v3 validation
```

## Repository Structure

| Path | Role | Runtime | Status |
| --- | --- | --- | --- |
| [`contracts/`](contracts/) | Shared schemas & example data (`game_piece.schema.json`, `game_piece.json`, `pieces.example.jsonl`, `robots.schema.json`, `robots.example.jsonl`). | N/A | Active |
| [`part1_cad/`](part1_cad/README.md) | CAD-to-contract extractor, schema validator, and headless Blender synthetic data renderer. | Local CPU (extract/validate) + Colab/Kaggle T4 (Blender) | Implemented |
| [`part2_robots/`](part2_robots/README.md) | Robot detection (YOLO), ByteTrack + optional CMC, lower-third HSV alliance ID, homography, clock sync, and TBA team binding (`robots.jsonl`). | Local CPU (tests/helpers) + Colab/Kaggle T4 (GPU inference) | Implemented |
| [`part3_pieces/`](part3_pieces/README.md) | Pluggable game piece detector (`zero-shot` YOLOE-26, tiled `yolo`, `cv` fallback) & tracker (`pieces.jsonl`). | Local CPU (tests/`cv`) + Colab/Kaggle T4 (GPU inference) | Implemented |
| [`part4_logic/`](part4_logic/README.md) | Deterministic possession/launch/scoring state machine, ballistic extrapolation, SQLite storage, and TBA validation. | Local CPU (Python stdlib only) | Implemented |

## Quick Start (Local CPU)

> **Hardware note:** Do **not** install `torch`, `ultralytics`, or Blender on a local CPU-only machine. Run GPU rendering and inference on **Google Colab or Kaggle T4 GPU** using the provided scripts/notebooks.

### 1. Run all unit tests (stdlib only)

```bash
python -m unittest part1_cad/test_schema.py -v
python -m unittest discover -s part2_robots/tests -v
python -m unittest discover -s part3_pieces/tests -v
python -m unittest part4_logic.tests.test_part4_logic -v
```

### 2. Validate the game piece contract

```bash
python part1_cad/schema_validator.py contracts/game_piece.json
```

### 3. Generate mock fixtures & test TBA validation offline

```bash
python -m part4_logic.tests.mock_data
python -m part4_logic.validate_tba \
  --db scout.db \
  --match-key 2026mock_qm1 \
  --mock-json part4_logic/tests/mock_tba_match.json
```

## Day-1 Season Adaptation Workflow

1. **Extract contract & renders (local CPU):**
   ```bash
   pip install -r part1_cad/requirements.txt
   python part1_cad/extract_game_piece.py models/game_piece.stl \
     --name fuel --units in --color-hex "#F2C900" \
     --game-year 2026 --game-name REBUILT \
     --preserve-zones --output contracts/game_piece.json
   ```
2. **Fill in `scoring_zones`** in [`contracts/game_piece.json`](contracts/game_piece.json) from the official game manual (box or cylinder volumes in field meters).
3. **Validate** with `python part1_cad/schema_validator.py contracts/game_piece.json`.
4. **Track robots (Colab/Kaggle T4):**
   Use [`part2_robots/colab_track_robots.ipynb`](part2_robots/colab_track_robots.ipynb) or `part2_robots/colab_track_robots.py` with your YOLO robot weights, `field_homography.json`, and `--match-key` to produce `robots.jsonl`.
5. **Run zero-shot piece detection immediately (Colab/Kaggle T4):**
   Use [`part3_pieces/colab_detect_pieces.ipynb`](part3_pieces/colab_detect_pieces.ipynb) or `colab_detect_pieces.py` with `--mode zero-shot`.
6. **Optional — synthetic dataset & custom YOLO (Colab/Kaggle T4):**
   Render 1,000 labeled images with `part1_cad/render_synthetic_blender.py`, train YOLO, then switch `part3_pieces` to `--mode yolo` for higher accuracy.
7. **Run scouting logic & validate against TBA (local CPU):**
   Process `robots.jsonl` + `pieces.jsonl` through `part4_logic` into `scout.db`, then run `part4_logic.validate_tba` with `TBA_API_KEY` set.

## Module Documentation

- [`part1_cad/README.md`](part1_cad/README.md) — CAD extraction, schema validation, and Blender synthetic rendering.
- [`part2_robots/README.md`](part2_robots/README.md) — Robot detection, ByteTrack + CMC, HSV alliance ID, homography, clock sync, TBA team binding, and `robots.jsonl` schema.
- [`part3_pieces/README.md`](part3_pieces/README.md) — Detector modes (`zero-shot`, `yolo`, `cv`), homography format, tiling, tracking, and `pieces.jsonl` schema.
- [`part4_logic/README.md`](part4_logic/README.md) — State machine, physics/ballistics, SQLite schema, CSV export, and TBA API v3 validation.
