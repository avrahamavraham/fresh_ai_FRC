"""CLI runner for live-feed or near-real-time FRC auto-scouting.

Heavy libraries (``cv2``, ``ultralytics``, ``numpy``) are imported lazily inside
``run_live_capture`` so CLI help and CPU unit tests work without GPU packages.

Subcommands:
  cache-schedule   Fetch & save TBA event rosters offline before matches start.
  run              Process a live RTSP/capture-card/stream/file feed into scout.db.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from part2_robots.alliance import TrackAllianceVoter, classify_alliance_from_frame
from part2_robots.homography import FieldHomography
from part2_robots.tba_binding import bind_tracklets_to_teams
from part2_robots.tracker import Detection, IoUTrackerFallback
from part3_pieces.config import load_game_piece_config
from part3_pieces.homography import FieldHomography as PieceHomography
from part3_pieces.tracker import VelocityKalmanTracker
from part4_logic.models import MatchEvent, PieceObs, RobotObs, load_game_piece
from part5_live.streaming_engine import LiveScoutEngine, LiveSessionConfig
from part5_live.tba_schedule import fetch_event_schedule, load_schedule_cache, save_schedule_cache


def _classify_period(match_time_s: float, auto_duration_s: float) -> str:
    return "auto" if match_time_s <= auto_duration_s else "teleop"


def _print_event(ev: MatchEvent) -> None:
    tag = f"{ev.event_type.upper()}"
    if ev.scored:
        tag += f" (+{ev.points:.0f} pts -> {ev.target_zone})"
    print(
        f"[t={ev.match_time_s:6.1f}s | {ev.period:6s}] "
        f"{ev.alliance.upper():4s} {ev.team_number:>4d} | {tag}"
    )


def _cmd_cache_schedule(args: argparse.Namespace) -> int:
    cache = fetch_event_schedule(args.event_key, api_key=args.api_key)
    out = save_schedule_cache(cache, args.output)
    print(f"Cached {len(cache.matches)} matches for {cache.event_key} -> {out}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    # Lazy GPU/video imports so local CPU environments stay lightweight.
    import cv2  # type: ignore[import-not-found]
    from ultralytics import YOLO  # type: ignore[import-not-found]

    gp_part4 = load_game_piece(args.config)
    gp_part3 = load_game_piece_config(args.config)

    robot_homography = FieldHomography.from_json(args.homography)
    piece_homography = PieceHomography.from_json(args.homography)

    roster = None
    if args.schedule_cache:
        cache = load_schedule_cache(args.schedule_cache)
        roster = cache.get_roster(args.match_key)
        if roster is None:
            print(f"Warning: {args.match_key} not found in {args.schedule_cache}; team IDs will stay 0.")

    print(f"Loading robot model: {args.robot_weights}")
    robot_model = YOLO(args.robot_weights)
    print(f"Loading piece model ({args.mode}): {args.piece_weights}")
    if args.mode == "zero-shot":
        from ultralytics import YOLOE  # type: ignore[import-not-found]

        piece_model = YOLOE(args.piece_weights)
        piece_model.set_classes(list(gp_part3.text_prompts))
    else:
        piece_model = YOLO(args.piece_weights)

    source: int | str = int(args.source) if str(args.source).isdigit() else str(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: failed to open video source {args.source!r}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    stride = max(1, int(args.stride))

    robot_tracker = IoUTrackerFallback(iou_threshold=0.25, max_age=10)
    piece_tracker = VelocityKalmanTracker(max_missed=5)
    alliance_voter = TrackAllianceVoter(max_history=9)

    track_starts: dict[int, dict[str, object]] = {}
    team_map: dict[int, int] = {}
    team_binding_done = False

    session = LiveSessionConfig(
        match_key=args.match_key,
        db_path=args.db,
        eval_every_frames=args.eval_every,
        export_csv_path=args.csv,
    )

    frame_idx = 0
    processed_idx = 0
    start_wall = time.monotonic()

    print(
        f"Live scouting started: match={args.match_key}, piece={gp_part4.name}, "
        f"fps={fps:.1f}, stride={stride} (~{fps / stride:.1f} eff fps). Press Ctrl+C to stop."
    )

    with LiveScoutEngine(session, gp_part4, on_event=_print_event) as engine:
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if (frame_idx - 1) % stride != 0:
                    continue
                if args.max_frames and processed_idx >= args.max_frames:
                    break

                processed_idx += 1
                match_time_s = (frame_idx - 1) / fps
                period = _classify_period(match_time_s, args.auto_duration)

                # --- Robot detection & tracking ---
                r_res = robot_model.predict(
                    frame_bgr,
                    imgsz=args.robot_imgsz,
                    conf=args.robot_conf,
                    device=args.device,
                    verbose=False,
                )[0]
                r_dets = []
                if r_res.boxes is not None and len(r_res.boxes) > 0:
                    for box in r_res.boxes:
                        xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
                        conf = float(box.conf[0])
                        r_dets.append(Detection(bbox_xyxy=xyxy, confidence=conf))

                r_tracks = robot_tracker.update(r_dets)
                frame_robots: list[RobotObs] = []
                for trk in r_tracks:
                    tid = int(trk.track_id)
                    bbox = trk.bbox_xyxy
                    conf = float(trk.confidence)
                    raw_side = classify_alliance_from_frame(frame_bgr, bbox)
                    side = alliance_voter.update(tid, raw_side)
                    x_m, y_m = robot_homography.project_bottom_center(bbox)

                    if tid not in track_starts and side in ("red", "blue"):
                        track_starts[tid] = {
                            "track_id": tid,
                            "alliance": side,
                            "x_m": x_m,
                            "y_m": y_m,
                            "obs_count": 1,
                        }
                    elif tid in track_starts:
                        track_starts[tid]["obs_count"] = int(track_starts[tid]["obs_count"]) + 1

                    frame_robots.append(
                        RobotObs(
                            frame=frame_idx,
                            match_time_s=round(match_time_s, 3),
                            period=period,
                            track_id=tid,
                            team_number=team_map.get(tid, 0),
                            alliance=side,
                            bbox_xyxy=bbox,
                            x_m=round(x_m, 3),
                            y_m=round(y_m, 3),
                            confidence=round(conf, 4),
                        )
                    )

                # Bind tracklets to TBA teams once we have ~3s of stable observations
                if roster is not None and not team_binding_done and match_time_s >= 3.0 and track_starts:
                    team_map = bind_tracklets_to_teams(
                        list(track_starts.values()),
                        roster,
                        field_width_m=args.field_width,
                    )
                    team_binding_done = bool(team_map)
                    if team_binding_done:
                        print(f"Bound tracklets to teams: {team_map}")

                # --- Game piece detection & tracking ---
                p_res = piece_model.predict(
                    frame_bgr,
                    imgsz=args.piece_imgsz,
                    conf=args.piece_conf,
                    device=args.device,
                    verbose=False,
                )[0]
                p_dets = []
                if p_res.boxes is not None and len(p_res.boxes) > 0:
                    for box in p_res.boxes:
                        xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
                        conf = float(box.conf[0])
                        p_dets.append({"bbox_xyxy": xyxy, "confidence": conf})

                p_tracks = piece_tracker.update(p_dets, dt_s=stride / fps)
                frame_pieces: list[PieceObs] = []
                for trk in p_tracks:
                    bbox = trk["bbox_xyxy"]
                    cx = 0.5 * (bbox[0] + bbox[2])
                    cy = 0.5 * (bbox[1] + bbox[3])
                    x_m, y_m = piece_homography.pixel_to_field(cx, cy)
                    frame_pieces.append(
                        PieceObs(
                            frame=frame_idx,
                            match_time_s=round(match_time_s, 3),
                            piece_track_id=int(trk["track_id"]),
                            bbox_xyxy=bbox,
                            center_xy=(round(cx, 1), round(cy, 1)),
                            x_m=round(x_m, 3),
                            y_m=round(y_m, 3),
                            confidence=round(float(trk["confidence"]), 4),
                            source_mode=args.mode,
                        )
                    )

                engine.ingest_frame(frame_robots, frame_pieces)

                if args.display:
                    cv2.imshow("FRC Live Scout", frame_bgr)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        except KeyboardInterrupt:
            print("\nStopping live capture early (finalizing database)...")
        finally:
            cap.release()
            if args.display:
                cv2.destroyAllWindows()

    elapsed = time.monotonic() - start_wall
    print(f"\nFinished {processed_idx} sampled frames in {elapsed:.1f}s ({processed_idx / max(elapsed, 1e-6):.1f} fps).")
    print(f"Live scoreboard: {engine.live_summary()}")
    print(f"Per-team stats:  {engine.per_team_scores()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Live-feed FRC auto-scouting runner (part5_live).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cache = sub.add_parser("cache-schedule", help="Pre-fetch TBA event match rosters offline.")
    p_cache.add_argument("--event-key", required=True, help="e.g. 2025isde1")
    p_cache.add_argument("--api-key", default=None, help="TBA API v3 key (or set TBA_API_KEY).")
    p_cache.add_argument("--output", default="schedule_cache.json")
    p_cache.set_defaults(func=_cmd_cache_schedule)

    p_run = sub.add_parser("run", help="Run live scouting on a camera, RTSP stream, or video file.")
    p_run.add_argument("--source", required=True, help="Camera index (0), RTSP/HLS URL, or .mp4 path.")
    p_run.add_argument("--config", default="contracts/game_piece.json")
    p_run.add_argument("--homography", required=True, help="Path to field_homography.json")
    p_run.add_argument("--match-key", required=True, help="e.g. 2025isde1_qm1")
    p_run.add_argument("--schedule-cache", default=None, help="Offline schedule_cache.json from cache-schedule.")
    p_run.add_argument("--robot-weights", default="yolo11s.pt")
    p_run.add_argument("--piece-weights", default="yoloe-26s-seg.pt")
    p_run.add_argument("--mode", choices=["zero-shot", "yolo"], default="yolo")
    p_run.add_argument("--stride", type=int, default=4, help="Process every Nth frame (4 ≈ 15fps on 60fps).")
    p_run.add_argument("--max-frames", type=int, default=0, help="Stop after N sampled frames (0 = until stream ends).")
    p_run.add_argument("--auto-duration", type=float, default=15.0, help="Auto duration in seconds (15.0 for 2025 REEFSCAPE).")
    p_run.add_argument("--field-width", type=float, default=8.052, help="Field width in meters (8.052 for 2025 REEFSCAPE).")
    p_run.add_argument("--robot-imgsz", type=int, default=960)
    p_run.add_argument("--piece-imgsz", type=int, default=960)
    p_run.add_argument("--robot-conf", type=float, default=0.35)
    p_run.add_argument("--piece-conf", type=float, default=0.25)
    p_run.add_argument("--device", default="0", help="GPU index ('0') or 'cpu'.")
    p_run.add_argument("--eval-every", type=int, default=10, help="Run state machine every N sampled frames.")
    p_run.add_argument("--db", default="scout.db")
    p_run.add_argument("--csv", default=None, help="Optional CSV export path on match end.")
    p_run.add_argument("--display", action="store_true", help="Show live preview window (press q to quit).")
    p_run.set_defaults(func=_cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
