"""Colab/Kaggle-ready wrapper for FRC robot detection, tracking, and ``robots.jsonl`` export.

Run this script on Google Colab or Kaggle (T4 GPU recommended). Do NOT install
``torch``, ``ultralytics``, or ``supervision`` on a local CPU-only machine.

Example (Colab cell):
    !pip install -r part2_robots/requirements-gpu.txt
    !python part2_robots/colab_track_robots.py \\
        --video /content/match.mp4 \\
        --weights /content/frc_robots_yolov8s.pt \\
        --homography /content/field_homography.json \\
        --match-key 2026casj_qm1 \\
        --output /content/robots.jsonl \\
        --enable-cmc
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow running directly via `python part2_robots/colab_track_robots.py`.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from part2_robots.alliance import TrackAllianceVoter, classify_alliance_from_frame
from part2_robots.clock_sync import (
    ClockConfig,
    ClockROI,
    MatchClockSynchronizer,
    read_timer_roi_ocr,
)
from part2_robots.homography import FieldHomography
from part2_robots.schema import RobotRecord, write_robots_jsonl
from part2_robots.tba_binding import (
    TBAMatchRoster,
    bind_tracklets_to_teams,
    fetch_tba_match_roster,
    parse_tba_match_json,
)
from part2_robots.tracker import ByteTrackWrapper, Detection


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect and track FRC robots into robots.jsonl.")
    p.add_argument("--video", required=True, help="Path to 1080p match broadcast video.")
    p.add_argument(
        "--weights",
        default="yolo11s.pt",
        help="Path to fine-tuned Ultralytics YOLO robot detector weights (.pt).",
    )
    p.add_argument(
        "--homography",
        required=True,
        help="JSON file with 3x3 matrix or 4-6+ pixel_points/field_points pairs.",
    )
    p.add_argument("--output", default="robots.jsonl", help="Output JSONL path.")
    p.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold.")
    p.add_argument("--iou", type=float, default=0.5, help="YOLO NMS IoU threshold.")
    p.add_argument("--imgsz", type=int, default=1280, help="Inference image size.")
    p.add_argument("--device", default="0", help="Ultralytics device ('0', 'cuda', or 'cpu').")
    p.add_argument(
        "--robot-class-ids",
        default=None,
        help="Optional comma-separated class IDs for robots (e.g., '0' for single-class weights).",
    )
    p.add_argument("--frame-stride", type=int, default=1, help="Process every Nth frame.")
    p.add_argument("--max-frames", type=int, default=None, help="Optional cap for quick tests.")
    p.add_argument(
        "--enable-cmc",
        action="store_true",
        help="Enable optical-flow camera motion compensation for panning broadcasts.",
    )

    # Match clock sync
    p.add_argument("--auto-duration-s", type=float, default=15.0)
    p.add_argument("--teleop-duration-s", type=float, default=135.0)
    p.add_argument(
        "--clock-roi",
        default=None,
        help="Timer overlay pixel box 'x1,y1,x2,y2' for optional OCR sync.",
    )
    p.add_argument("--ocr-backend", default="pytesseract", choices=["pytesseract", "easyocr"])
    p.add_argument("--ocr-stride", type=int, default=10, help="Run OCR every N processed frames.")

    # TBA binding
    p.add_argument("--match-key", default=None, help="TBA match key (e.g., 2026casj_qm1).")
    p.add_argument(
        "--tba-json",
        default=None,
        help="Optional offline TBA /match/{key} JSON file (instead of live API call).",
    )
    p.add_argument("--field-width-m", type=float, default=8.21)
    p.add_argument(
        "--red-on-left",
        action="store_true",
        help="Flip default station Y ordering when red alliance driver wall is on the left.",
    )
    return p.parse_args()


def _load_roster(args: argparse.Namespace) -> TBAMatchRoster | None:
    if args.tba_json:
        data = json.loads(Path(args.tba_json).read_text(encoding="utf-8"))
        return parse_tba_match_json(data)
    if args.match_key:
        return fetch_tba_match_roster(args.match_key)
    return None


def _run_yolo_frame(
    model: Any,
    frame_bgr: Any,
    conf: float,
    iou: float,
    imgsz: int,
    device: str,
    class_ids: list[int] | None,
) -> list[Detection]:
    results = model.predict(
        source=frame_bgr,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        classes=class_ids,
        verbose=False,
    )
    dets: list[Detection] = []
    if not results:
        return dets
    boxes = results[0].boxes
    if boxes is None:
        return dets
    for i in range(len(boxes)):
        xyxy = boxes.xyxy[i].tolist()
        score = float(boxes.conf[i].item())
        cid = int(boxes.cls[i].item()) if boxes.cls is not None else 0
        dets.append(
            Detection(
                bbox_xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                confidence=score,
                class_id=cid,
            )
        )
    return dets


def main() -> None:
    args = _parse_args()

    # Lazy GPU/CV imports so this file remains safely importable on CPU-only machines.
    import cv2
    from ultralytics import YOLO

    homography = FieldHomography.from_json(args.homography)
    roster = _load_roster(args)
    class_ids = (
        [int(c.strip()) for c in args.robot_class_ids.split(",") if c.strip()]
        if args.robot_class_ids
        else None
    )
    clock_roi = (
        ClockROI(*(int(v.strip()) for v in args.clock_roi.split(",")))
        if args.clock_roi
        else None
    )

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    model = YOLO(args.weights)
    tracker = ByteTrackWrapper(
        frame_rate=int(round(fps / max(1, args.frame_stride))),
        enable_cmc=args.enable_cmc,
    )
    voter = TrackAllianceVoter(min_votes=3)
    clock = MatchClockSynchronizer(
        fps=fps,
        config=ClockConfig(
            auto_duration_s=args.auto_duration_s,
            teleop_duration_s=args.teleop_duration_s,
        ),
    )

    raw_rows: list[dict[str, Any]] = []
    track_first_seen: dict[int, dict[str, Any]] = {}
    track_counts: dict[int, int] = {}

    frame_idx = 0
    processed = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx % max(1, args.frame_stride) != 0:
                frame_idx += 1
                continue
            if args.max_frames is not None and processed >= args.max_frames:
                break

            ocr_sec: int | None = None
            if clock_roi is not None and processed % max(1, args.ocr_stride) == 0:
                try:
                    ocr_sec = read_timer_roi_ocr(frame_bgr, clock_roi, backend=args.ocr_backend)
                except Exception:
                    ocr_sec = None
            match_time_s, period = clock.update(frame_idx, ocr_sec)

            dets = _run_yolo_frame(
                model=model,
                frame_bgr=frame_bgr,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                device=args.device,
                class_ids=class_ids,
            )
            tracked = tracker.update(dets, frame_bgr=frame_bgr)

            for trk in tracked:
                raw_alliance, _, _ = classify_alliance_from_frame(frame_bgr, trk.bbox_xyxy)
                alliance = voter.update(trk.track_id, raw_alliance)
                x_m, y_m = homography.project_bbox_bottom_center(trk.bbox_xyxy)

                track_counts[trk.track_id] = track_counts.get(trk.track_id, 0) + 1
                if trk.track_id not in track_first_seen and alliance in ("red", "blue"):
                    track_first_seen[trk.track_id] = {
                        "track_id": trk.track_id,
                        "alliance": alliance,
                        "x_m": x_m,
                        "y_m": y_m,
                    }

                raw_rows.append(
                    {
                        "frame": frame_idx,
                        "match_time_s": match_time_s,
                        "period": period,
                        "track_id": trk.track_id,
                        "alliance_hint": alliance,
                        "bbox_xyxy": trk.bbox_xyxy,
                        "x_m": x_m,
                        "y_m": y_m,
                        "confidence": trk.confidence,
                    }
                )

            frame_idx += 1
            processed += 1
    finally:
        cap.release()

    # Finalize tracklet consensus alliance and bind tracklets to TBA team numbers.
    team_map: dict[int, int] = {}
    if roster is not None:
        starts = []
        for tid, info in track_first_seen.items():
            starts.append(
                {
                    **info,
                    "alliance": voter.get(tid),
                    "obs_count": track_counts.get(tid, 0),
                }
            )
        team_map = bind_tracklets_to_teams(
            starts,
            roster=roster,
            field_width_m=args.field_width_m,
            blue_stations_descending=not args.red_on_left,
            red_stations_descending=args.red_on_left,
        )

    records = [
        RobotRecord(
            frame=row["frame"],
            match_time_s=row["match_time_s"],
            period=row["period"],
            track_id=row["track_id"],
            team_number=team_map.get(row["track_id"], 0),
            alliance=voter.get(row["track_id"]),
            bbox_xyxy=row["bbox_xyxy"],
            x_m=row["x_m"],
            y_m=row["y_m"],
            confidence=row["confidence"],
        )
        for row in raw_rows
    ]
    count = write_robots_jsonl(records, args.output)
    print(f"Wrote {count} robot observations ({len(team_map)} teams bound) -> {args.output}")


if __name__ == "__main__":
    main()
