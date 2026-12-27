# part5_live — Live-Feed Auto-Scouting Runner

Runs `part2_robots`, `part3_pieces`, and `part4_logic` together in a single live frame loop without writing intermediate JSONL files.

## Files

- `tba_schedule.py` — Fetches `/event/{event_key}/matches/simple` once and caches team rosters offline (`schedule_cache.json`).
- `streaming_engine.py` — `LiveScoutEngine`: feeds live `RobotObs` / `PieceObs` into `part4_logic.state_machine.MatchProcessor`, deduplicates events, writes to `scout.db`, tracks live alliance/team totals, and exports CSV on match end.
- `live_runner.py` — CLI entry point for RTSP/HLS/USB capture card/file streams (lazy-imports `cv2` and `ultralytics`).
- `tests/test_part5_live.py` — Offline stdlib-only unit tests.

## Quick Start

### 1. Run local CPU unit tests (zero heavy dependencies)
```bash
python -m unittest discover -s part5_live/tests -v
```

### 2. Pre-cache the event schedule before matches start
```bash
export TBA_API_KEY="your_tba_key"
python -m part5_live.live_runner cache-schedule \
  --event-key 2025isde1 \
  --output schedule_cache.json
```

### 3. Run live scouting (GPU machine recommended)
```bash
python -m part5_live.live_runner run \
  --source 0 \
  --config contracts/game_piece.json \
  --homography field_homography.json \
  --schedule-cache schedule_cache.json \
  --match-key 2025isde1_qm1 \
  --robot-weights yolo11s.pt \
  --piece-weights coral_synth.pt \
  --mode yolo \
  --stride 4 \
  --auto-duration 15.0 \
  --field-width 8.052 \
  --db scout.db \
  --csv qm1_events.csv
```

### Tips for Event Day
- Use a **fixed tripod camera** in the stands so `field_homography.json` stays valid all day without camera motion compensation.
- Use `--stride 4` on a 60 fps feed (~15 fps effective) and a small synthetic-trained `--mode yolo` model for real-time speed.
- If running without a GPU on-site, record each 2.5-minute match clip to disk and pass `--source match.mp4` on a Colab/Kaggle T4 right after the buzzer.
