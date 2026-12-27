# %% [markdown]
# # Part 3 — Colab / Kaggle T4 GPU Game Piece Detection & Tracking
#
# Run this script/notebook on a **T4 GPU** runtime (Google Colab or Kaggle).
# Changing FRC games only requires swapping `contracts/game_piece.json`
# (and `reference_renders` / synthetic-trained `weights` if using `--mode yolo`).
#
# Modes:
# - `zero-shot` (Day 1, zero training): Ultralytics YOLOE-26 with `text_prompts`
#   + visual prompting from `reference_renders`.
# - `yolo` (higher accuracy): Tiled Ultralytics YOLO (960px overlapping crops)
#   using custom weights trained on synthetic CAD data.

# %%
# Install GPU dependencies (run in Colab/Kaggle cell only, never locally)
# !pip install -q -r part3_pieces/requirements-gpu.txt

# %%
from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure repo root is importable when executed from part3_pieces/ or Colab /content.
REPO_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from part3_pieces.pipeline import main as pipeline_main

# %%
# --- User Configuration (edit for your match & Colab/Kaggle paths) ---
MODE = os.environ.get("PIECE_MODE", "zero-shot")  # "zero-shot" or "yolo"
VIDEO_PATH = os.environ.get("MATCH_VIDEO", "match_1080p.mp4")
CONFIG_PATH = os.environ.get("GAME_PIECE_CONFIG", "contracts/game_piece.json")
HOMOGRAPHY_PATH = os.environ.get("FIELD_HOMOGRAPHY", "")  # optional JSON path
WEIGHTS_PATH = os.environ.get("YOLO_WEIGHTS", "yoloe-26s-seg.pt")  # or weights/fuel_best.pt
OUTPUT_PATH = os.environ.get("OUTPUT_JSONL", "pieces.jsonl")

TILE_SIZE = 960
OVERLAP = 0.20
CONF = 0.25
ENABLE_CV_CROSSCHECK = True
ENABLE_CV_FALLBACK = True
TRACKER = "bytetrack"  # "bytetrack" or "velocity"
STRIDE = 1
MAX_FRAMES = 0  # 0 = full match

# %%
def build_cli_args() -> list[str]:
    args = [
        "--video", VIDEO_PATH,
        "--config", CONFIG_PATH,
        "--mode", MODE,
        "--tile-size", str(TILE_SIZE),
        "--overlap", str(OVERLAP),
        "--conf", str(CONF),
        "--tracker", TRACKER,
        "--stride", str(STRIDE),
        "--max-frames", str(MAX_FRAMES),
        "--device", "0",
        "--output", OUTPUT_PATH,
    ]
    if WEIGHTS_PATH:
        args.extend(["--weights", WEIGHTS_PATH])
    if HOMOGRAPHY_PATH:
        args.extend(["--homography", HOMOGRAPHY_PATH])
    if ENABLE_CV_CROSSCHECK:
        args.append("--cv-crosscheck")
    if ENABLE_CV_FALLBACK:
        args.append("--cv-fallback")
    return args


if __name__ == "__main__":
    cli_args = build_cli_args()
    print("Running Part 3 pipeline with:", " ".join(cli_args))
    raise SystemExit(pipeline_main(cli_args))
