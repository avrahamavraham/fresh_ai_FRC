# Part 3 — Game Piece Detection & Tracking

Pluggable, Day-1 adaptable game piece detector and tracker for 1080p FRC match video. Changing games only requires swapping [`contracts/game_piece.json`](../contracts/game_piece.json) (and `reference_renders` / synthetic-trained YOLO weights when using `--mode yolo`).

> **Local machine note:** Do **not** install `torch`, `ultralytics`, or run GPU inference locally. Run only the lightweight CPU unit tests on this machine, and run GPU detection on **Google Colab or Kaggle T4 GPU** using `colab_detect_pieces.py` or `colab_detect_pieces.ipynb`.

## Files

| File | Purpose |
| --- | --- |
| `config.py` | Loads & validates `contracts/game_piece.json` (`name`, `text_prompts`, `dimensions_m`, `shape`, `hsv_range`, `reference_renders`, `scoring_zones`). |
| `homography.py` | Pure-Python 3x3 field homography (`pixel <-> field meters`) and expected pixel-size bounds at any image coordinate. |
| `tiling.py` | Overlapping square tile generator (e.g., 960x960 crops for 1080p) and cross-tile NMS. |
| `cv_filter.py` | Classical CV cross-check & fallback: HSV masking (with hue wrap-around for red pieces), per-video median background subtraction, and homography-based size filtering. |
| `detectors.py` | Interchangeable backends: `--mode zero-shot` (YOLOE-26 text + visual prompting), `--mode yolo` (tiled Ultralytics YOLO), and `--mode cv` (classical fallback). |
| `tracker.py` | `VelocityKalmanTracker` (pure-Python constant-velocity linker for fast projectiles) and `ByteTrackAdapter` (`supervision.ByteTrack` on Colab/Kaggle with seamless fallback). |
| `schema.py` | Strict validator and JSONL I/O for `pieces.jsonl`. |
| `pipeline.py` | End-to-end CLI processing 1080p match video into `pieces.jsonl`. |
| `colab_detect_pieces.py` | Turnkey Colab/Kaggle T4 GPU script (`# %%` cells). |
| `colab_detect_pieces.ipynb` | Ready-to-upload Colab/Kaggle T4 GPU notebook. |
| `requirements-cpu.txt` | Optional local CPU deps (`numpy`, `opencv-python-headless`). Unit tests require stdlib only. |
| `requirements-gpu.txt` | Colab/Kaggle GPU deps (`ultralytics`, `supervision`, etc.). |
| `tests/test_part3.py` | Zero-dependency CPU `unittest` suite. |

## Output Schema (`pieces.jsonl`)

Each line is a JSON object matching [`contracts/pieces.example.jsonl`](../contracts/pieces.example.jsonl) and `part4_logic.models.PieceObs`:

```json
{"frame":0,"match_time_s":0.0,"piece_track_id":1,"bbox_xyxy":[412.0,618.0,438.0,644.0],"center_xy":[425.0,631.0],"x_m":3.1,"y_m":3.9,"confidence":0.84,"source_mode":"zero-shot+cv"}
```

| Field | Type | Description |
| --- | --- | --- |
| `frame` | `int` | 0-indexed video frame number. |
| `match_time_s` | `float` | Timestamp in seconds (`frame / fps`). |
| `piece_track_id` | `int` | Stable track ID across frames. |
| `bbox_xyxy` | `[float, float, float, float]` | Pixel bounding box `[x1, y1, x2, y2]`. |
| `center_xy` | `[float, float]` | Pixel center `[cx, cy]`. |
| `x_m`, `y_m` | `float` | Ground-plane field coordinates in meters (from homography; `0.0` if omitted). |
| `confidence` | `float` | Detection confidence in `[0.0, 1.0]`. |
| `source_mode` | `str` | Backend origin: `zero-shot`, `yolo`, `zero-shot+cv`, `yolo+cv`, `cv-fallback`, or `cv`. |

## Detector Modes

### 1. `--mode zero-shot` (Day 1, Zero Training)
Uses **Ultralytics YOLOE-26** combining `text_prompts` and visual prompting from `reference_renders` in `contracts/game_piece.json`. Ideal for kickoff / Week 0 before synthetic YOLO weights are trained.

```bash
python -m part3_pieces.pipeline \
  --video match_1080p.mp4 \
  --config contracts/game_piece.json \
  --homography field_homography.json \
  --mode zero-shot \
  --weights yoloe-26s-seg.pt \
  --cv-crosscheck \
  --cv-fallback \
  --tracker bytetrack \
  --output pieces.jsonl
```

### 2. `--mode yolo` (Higher Accuracy, Synthetic CAD Weights)
Runs **tiled Ultralytics YOLO inference** (default `960x960` crops with `0.20` overlap for 1080p video) and merges cross-tile detections with NMS so small game pieces keep pixel detail.

```bash
python -m part3_pieces.pipeline \
  --video match_1080p.mp4 \
  --config contracts/game_piece.json \
  --homography field_homography.json \
  --mode yolo \
  --weights weights/fuel_best.pt \
  --tile-size 960 \
  --overlap 0.20 \
  --cv-crosscheck \
  --tracker bytetrack \
  --output pieces.jsonl
```

### Classical CV Cross-Check & Fallback
Passing `--cv-crosscheck` runs:
1. HSV masking from `hsv_range` (automatically handles hue wrap-around `low[0] > high[0]` for red pieces).
2. Per-video median background subtraction (samples evenly spaced frames across the match) to suppress static field elements of the same color.
3. Expected pixel-size filtering computed from `dimensions_m` and the field homography.

Matching detections are boosted and tagged `zero-shot+cv` or `yolo+cv`. Passing `--cv-fallback` additionally emits unmatched, size-valid CV candidates as `cv-fallback`.

## Homography JSON Format

Pass `--homography field_homography.json` containing a 3x3 pixel-to-field matrix:

```json
{
  "pixel_to_field": [
    [0.0085, 0.0, 0.0],
    [0.0, -0.0085, 8.07],
    [0.0, 0.0, 1.0]
  ]
}
```

## Running Lightweight CPU Unit Tests Locally

No GPU, `torch`, or `ultralytics` required (pure Python stdlib):

```bash
python -m unittest discover -s part3_pieces/tests -v
```
