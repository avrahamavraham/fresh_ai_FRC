"""CLI pipeline: 1080p match video -> ``pieces.jsonl``.

Example (Colab/Kaggle T4 GPU, Day-1 zero-shot YOLOE-26):
    python -m part3_pieces.pipeline \\
        --video match.mp4 \\
        --config contracts/game_piece.json \\
        --homography field_homography.json \\
        --mode zero-shot \\
        --cv-crosscheck \\
        --output pieces.jsonl

Example (Colab/Kaggle T4 GPU, synthetic-trained tiled YOLO):
    python -m part3_pieces.pipeline \\
        --video match.mp4 \\
        --config contracts/game_piece.json \\
        --homography field_homography.json \\
        --mode yolo \\
        --weights weights/fuel_best.pt \\
        --tile-size 960 --overlap 0.2 \\
        --cv-crosscheck \\
        --output pieces.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .config import load_game_piece_config
from .cv_filter import (
    CVFilterConfig,
    MedianBackgroundSubtractor,
    cross_check_detections,
    extract_cv_candidates,
)
from .detectors import create_detector
from .homography import FieldHomography
from .schema import PieceRecord, write_pieces_jsonl
from .tracker import ByteTrackAdapter, VelocityKalmanTracker


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Detect and track FRC game pieces from match video into pieces.jsonl."
    )
    p.add_argument("--video", required=True, help="Path to 1080p match video (.mp4).")
    p.add_argument(
        "--config",
        default="contracts/game_piece.json",
        help="Path to contracts/game_piece.json.",
    )
    p.add_argument(
        "--homography",
        default=None,
        help="Path to 3x3 pixel-to-field homography JSON. If omitted, emits x_m=0, y_m=0.",
    )
    p.add_argument(
        "--mode",
        choices=("zero-shot", "yolo", "cv"),
        default="zero-shot",
        help="Detector backend mode.",
    )
    p.add_argument(
        "--weights",
        default=None,
        help="Model weights (.pt). Optional for zero-shot (default yoloe-26s-seg.pt), required for yolo.",
    )
    p.add_argument("--tile-size", type=int, default=960, help="Tile crop size for --mode yolo.")
    p.add_argument("--overlap", type=float, default=0.20, help="Tile overlap fraction for --mode yolo.")
    p.add_argument("--imgsz", type=int, default=1280, help="Inference image size for --mode zero-shot.")
    p.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    p.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold.")
    p.add_argument("--device", default="0", help="Ultralytics device ('0', 'cuda', or 'cpu').")
    p.add_argument(
        "--tracker",
        choices=("velocity", "bytetrack"),
        default="bytetrack",
        help="Tracking backend ('bytetrack' uses supervision if installed, else velocity-Kalman).",
    )
    p.add_argument(
        "--cv-crosscheck",
        action="store_true",
        help="Cross-check detections with HSV + median background + expected-size filter.",
    )
    p.add_argument(
        "--cv-fallback",
        action="store_true",
        help="When --cv-crosscheck is active, add unmatched CV candidates as 'cv-fallback'.",
    )
    p.add_argument(
        "--bg-samples",
        type=int,
        default=25,
        help="Number of frames sampled across the video for median background subtraction.",
    )
    p.add_argument("--stride", type=int, default=1, help="Process every Nth frame.")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after N processed frames (0 = all).")
    p.add_argument("--output", default="pieces.jsonl", help="Output JSONL path.")
    p.add_argument(
        "--base-dir",
        default=None,
        help="Base directory for resolving reference_renders paths from game_piece.json.",
    )
    return p


def run_pipeline(args: argparse.Namespace) -> int:
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Video decoding requires OpenCV ('opencv-python-headless'). "
            "Run part3_pieces/colab_detect_pieces.py on Colab/Kaggle T4 GPU for full inference."
        ) from exc

    contract = load_game_piece_config(args.config)
    homography = FieldHomography.from_json(args.homography) if args.homography else None

    bg_subtractor: MedianBackgroundSubtractor | None = None
    if args.cv_crosscheck or args.mode == "cv":
        bg_subtractor = MedianBackgroundSubtractor(max_samples=args.bg_samples)
        bg_subtractor.build_from_video(args.video)

    detector = create_detector(
        mode=args.mode,
        contract=contract,
        weights=args.weights,
        tile_size=args.tile_size,
        overlap=args.overlap,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        imgsz=args.imgsz,
        homography=homography,
        bg_subtractor=bg_subtractor,
        reference_base_dir=args.base_dir or Path(args.config).resolve().parent.parent,
    )

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if args.tracker == "bytetrack":
            tracker: ByteTrackAdapter | VelocityKalmanTracker = ByteTrackAdapter(frame_rate=fps)
        else:
            tracker = VelocityKalmanTracker()

        cv_cfg = CVFilterConfig()
        records: list[PieceRecord] = []
        frame_idx = 0
        processed = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % max(1, args.stride) != 0:
                frame_idx += 1
                continue

            raw_dets = detector.detect(frame)
            fused: list[tuple[tuple[float, float, float, float], float, str]]
            if args.cv_crosscheck and args.mode != "cv":
                cv_cands = extract_cv_candidates(
                    frame_bgr=frame,
                    hsv_range=contract.hsv_range,
                    dimensions_m=contract.dimensions_m,
                    homography=homography,
                    bg_subtractor=bg_subtractor,
                    config=cv_cfg,
                )
                fused = cross_check_detections(
                    detector_boxes=[d.bbox_xyxy for d in raw_dets],
                    detector_confs=[d.confidence for d in raw_dets],
                    cv_candidates=cv_cands,
                    base_source_mode=args.mode,
                    enable_fallback=bool(args.cv_fallback),
                    config=cv_cfg,
                )
            else:
                fused = [(d.bbox_xyxy, d.confidence, d.source_mode) for d in raw_dets]

            tracks = tracker.update(frame_idx, fused)
            match_time_s = frame_idx / fps

            for trk in tracks:
                cx, cy = trk.center_xy
                if homography is not None:
                    # Use bottom-center of bbox for ground-plane projection.
                    _, _, _, by2 = trk.bbox_xyxy
                    x_m, y_m = homography.to_field(cx, by2)
                else:
                    x_m, y_m = 0.0, 0.0
                records.append(
                    PieceRecord(
                        frame=frame_idx,
                        match_time_s=match_time_s,
                        piece_track_id=trk.track_id,
                        bbox_xyxy=trk.bbox_xyxy,
                        center_xy=(cx, cy),
                        x_m=x_m,
                        y_m=y_m,
                        confidence=trk.confidence,
                        source_mode=trk.source_mode,
                    )
                )

            frame_idx += 1
            processed += 1
            if args.max_frames > 0 and processed >= args.max_frames:
                break
    finally:
        cap.release()

    return write_pieces_jsonl(records, args.output)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    count = run_pipeline(args)
    print(f"Wrote {count} records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
