# Part 2: Robot Detection, Tracking, and Team Binding (`part2_robots`)

Season-independent robot tracking module that turns a 1080p FRC match broadcast video into `robots.jsonl` for [`part4_logic`](../part4_logic/README.md).

> **Environment rule:** Do **not** install `torch`, `ultralytics`, `supervision`, or heavy OCR models locally. Run GPU inference on **Google Colab or Kaggle T4 GPU** using `colab_track_robots.py`. All core modules and unit tests run locally with Python stdlib only.

## Components

| File | Role | Local Dependencies |
| --- | --- | --- |
| [`schema.py`](schema.py) | `RobotRecord`, validation, and `robots.jsonl` I/O matching [`contracts/robots.schema.json`](../contracts/robots.schema.json). | Stdlib only |
| [`homography.py`](homography.py) | Pure-Python normalized DLT homography fitting from 4–6+ field corners, bottom-center bbox projection to `(x_m, y_m)`, and reprojection error diagnostics. | Stdlib only |
| [`alliance.py`](alliance.py) | Lower-third HSV red vs. blue bumper ratio classifier (handles OpenCV red hue wrap-around `0..12` & `168..179`) plus `TrackAllianceVoter`. | Stdlib only (`cv2`/`numpy` lazy) |
| [`clock_sync.py`](clock_sync.py) | Timer ROI parser and `MatchClockSynchronizer` handling `auto → pause → teleop` transitions with optional lazy `pytesseract`/`easyocr` backend. | Stdlib only (OCR lazy) |
| [`tba_binding.py`](tba_binding.py) | TBA API v3 `/match/{key}` roster lookup and exact minimum-cost permutation binding of tracklets to station team numbers. | Stdlib only (`urllib.request`) |
| [`tracker.py`](tracker.py) | `ByteTrackWrapper` (`supervision.ByteTrack`) with optional optical-flow camera motion compensation (`CameraMotionEstimator`), plus `IoUTrackerFallback` for CPU tests. | Stdlib only (`supervision`/`cv2` lazy) |
| [`colab_track_robots.py`](colab_track_robots.py) | Turnkey Colab/Kaggle CLI wrapper around Ultralytics YOLO robot detection + ByteTrack + HSV + homography + clock sync + TBA binding. | Colab/Kaggle T4 GPU (`requirements-gpu.txt`) |

## Output Schema (`robots.jsonl`)

Documented formally in [`contracts/robots.schema.json`](../contracts/robots.schema.json) with a sample file in [`contracts/robots.example.jsonl`](../contracts/robots.example.jsonl):

```json
{"frame":0,"match_time_s":0.0,"period":"auto","track_id":1,"team_number":254,"alliance":"blue","bbox_xyxy":[180.0,540.0,260.0,650.0],"x_m":1.2,"y_m":6.4,"confidence":0.93}
```

Fields: `frame`, `match_time_s`, `period` (`auto` | `teleop` | `pause` | `unknown`), `track_id`, `team_number`, `alliance` (`red` | `blue` | `unknown`), `bbox_xyxy`, `x_m`, `y_m`, `confidence`.

## Field Homography Config

Create a `field_homography.json` with 4 to 6 clicked 1080p carpet corner pixels mapped to field meters (BL, BR, TR, TL for standard 16.54 m × 8.21 m):

```json
{
  "pixel_points": [[120, 920], [1800, 920], [1540, 260], [380, 260]],
  "field_points": [[0.0, 0.0], [16.54, 0.0], [16.54, 8.21], [0.0, 8.21]]
}
```

`FieldHomography.from_json()` also accepts a precomputed 3×3 `"pixel_to_field"` or `"H"` matrix.

## Getting / Fine-Tuning Robot Detector Weights (Roboflow Universe)

Because FRC robot bumpers and chassis look similar across seasons, a single small YOLO detector (`yolo11s.pt` or `yolov8s.pt`) transfers well Day 1 across years:

1. Search **Roboflow Universe** for multi-year FRC broadcast robot datasets (e.g., query `"FRC robot"`, `"FIRST robotics field"`, combining 2023–2026 events for varied lighting, camera angles, and bumper styles).
2. Export the combined dataset in **YOLOv8 / YOLO11** format (`data.yaml` + `images/` + `labels/`).
3. Fine-tune on Google Colab or Kaggle T4 GPU (typically 30–60 epochs at `imgsz=1280` takes ~20–40 min):
   ```bash
   !pip install -r part2_robots/requirements-gpu.txt
   !yolo detect train model=yolo11s.pt data=/content/frc_robots/data.yaml imgsz=1280 epochs=50 batch=8
   ```
4. Pass the resulting weights (`runs/detect/train/weights/best.pt`) to `--weights` in `colab_track_robots.py`.

## Running on Colab / Kaggle T4 GPU

```bash
!pip install -r part2_robots/requirements-gpu.txt
!python part2_robots/colab_track_robots.py \
  --video /content/match.mp4 \
  --weights /content/best.pt \
  --homography /content/field_homography.json \
  --match-key 2026casj_qm1 \
  --clock-roi 880,960,1040,1020 \
  --auto-duration-s 20 \
  --teleop-duration-s 140 \
  --enable-cmc \
  --output /content/robots.jsonl
```

For offline testing without `TBA_API_KEY`, pass `--tba-json path/to/match.json` instead of `--match-key`.

## Local CPU Unit Tests

```bash
python -m unittest discover -s part2_robots/tests -v
```
