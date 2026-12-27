"""Lightweight CPU-only unit tests for Part 3 (zero external dependencies)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from part3_pieces.config import GamePieceContract, HsvRange, load_game_piece_config
from part3_pieces.cv_filter import (
    CVCandidate,
    CVFilterConfig,
    connected_components_from_binary_mask,
    cross_check_detections,
    filter_by_expected_size,
    hsv_in_range_pixel,
    median_background_rgb,
    rgb_to_opencv_hsv,
    subtract_background_mask_rgb,
)
from part3_pieces.detectors import TiledYOLODetector, ZeroShotYOLOE26Detector, create_detector
from part3_pieces.homography import FieldHomography
from part3_pieces.schema import (
    PieceRecord,
    load_pieces_jsonl,
    validate_piece_record,
    write_pieces_jsonl,
)
from part3_pieces.tiling import compute_iou_xyxy, generate_tiles, nms_xyxy
from part3_pieces.tracker import ByteTrackAdapter, VelocityKalmanTracker


class TestConfig(unittest.TestCase):
    def test_load_repo_game_piece_contract(self) -> None:
        cfg = load_game_piece_config(REPO_ROOT / "contracts" / "game_piece.json")
        self.assertEqual(cfg.name, "fuel")
        self.assertEqual(cfg.shape, "sphere")
        self.assertEqual(len(cfg.dimensions_m), 3)
        self.assertGreaterEqual(len(cfg.text_prompts), 2)
        self.assertGreaterEqual(len(cfg.reference_renders), 1)
        self.assertGreaterEqual(len(cfg.scoring_zones), 1)
        self.assertFalse(cfg.hsv_range.wraps_hue)
        self.assertAlmostEqual(cfg.nominal_diameter_m, 0.1501, places=4)

    def test_missing_field_raises(self) -> None:
        with self.assertRaises(ValueError):
            GamePieceContract.from_dict({"name": "note"})

    def test_red_hue_wrap_around(self) -> None:
        r = HsvRange(low=(170, 100, 100), high=(10, 255, 255))
        self.assertTrue(r.wraps_hue)
        self.assertTrue(hsv_in_range_pixel((175, 180, 200), r))
        self.assertTrue(hsv_in_range_pixel((5, 180, 200), r))
        self.assertFalse(hsv_in_range_pixel((90, 180, 200), r))

    def test_invalid_hue_bounds_raises(self) -> None:
        with self.assertRaises(ValueError):
            HsvRange(low=(0, 50, 50), high=(180, 255, 255))


class TestHomography(unittest.TestCase):
    def test_roundtrip_and_expected_size(self) -> None:
        h = FieldHomography.from_scale(meters_per_pixel_x=0.01, meters_per_pixel_y=0.01, origin_field_m=(1.0, 2.0))
        xm, ym = h.to_field(250.0, 100.0)
        self.assertAlmostEqual(xm, 3.5, places=6)
        self.assertAlmostEqual(ym, 3.0, places=6)
        u, v = h.to_pixel(xm, ym)
        self.assertAlmostEqual(u, 250.0, places=6)
        self.assertAlmostEqual(v, 100.0, places=6)

        w_px, h_px = h.expected_pixel_size(250.0, 100.0, (0.15, 0.15, 0.15))
        self.assertAlmostEqual(w_px, 15.0, places=4)
        self.assertAlmostEqual(h_px, 15.0, places=4)

        min_px, max_px = h.expected_pixel_size_range(250.0, 100.0, (0.15, 0.15, 0.15))
        self.assertLess(min_px, 15.0)
        self.assertGreater(max_px, 15.0)

    def test_load_from_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "h.json"
            p.write_text(json.dumps({"pixel_to_field": [[0.01, 0, 0], [0, 0.01, 0], [0, 0, 1]]}), encoding="utf-8")
            h = FieldHomography.from_json(p)
            self.assertEqual(h.to_field(100, 200), (1.0, 2.0))


class TestTilingAndNMS(unittest.TestCase):
    def test_1080p_tiles_cover_full_frame(self) -> None:
        tiles = generate_tiles(1920, 1080, tile_size=960, overlap=0.2)
        self.assertGreaterEqual(len(tiles), 4)
        self.assertEqual(min(t.x1 for t in tiles), 0)
        self.assertEqual(max(t.x2 for t in tiles), 1920)
        self.assertEqual(min(t.y1 for t in tiles), 0)
        self.assertEqual(max(t.y2 for t in tiles), 1080)
        for t in tiles:
            self.assertEqual(t.width, 960)
            self.assertEqual(t.height, 960)

    def test_nms_suppresses_duplicates(self) -> None:
        boxes = [
            (10.0, 10.0, 50.0, 50.0),
            (12.0, 12.0, 52.0, 52.0),
            (200.0, 200.0, 240.0, 240.0),
        ]
        scores = [0.9, 0.8, 0.7]
        keep = nms_xyxy(boxes, scores, iou_threshold=0.5)
        self.assertEqual(keep, [0, 2])
        self.assertAlmostEqual(compute_iou_xyxy(boxes[0], boxes[2]), 0.0)


class TestCVFilter(unittest.TestCase):
    def test_rgb_to_opencv_hsv_yellow(self) -> None:
        h, s, v = rgb_to_opencv_hsv(242, 201, 0)
        self.assertTrue(20 <= h <= 35, f"Unexpected yellow hue {h}")
        self.assertGreater(s, 200)
        self.assertGreater(v, 200)

    def test_median_background_ignores_static_yellow_element(self) -> None:
        yellow = (242, 201, 0)
        carpet = (40, 45, 50)
        hsv = HsvRange(low=(20, 120, 120), high=(38, 255, 255))

        # 6x6 frames: static yellow patch at (0,0)-(1,1) in all frames.
        def make_frame(ball_xy: tuple[int, int] | None) -> list[list[tuple[int, int, int]]]:
            img = [[carpet for _ in range(6)] for _ in range(6)]
            for y in (0, 1):
                for x in (0, 1):
                    img[y][x] = yellow
            if ball_xy is not None:
                bx, by = ball_xy
                img[by][bx] = yellow
            return img

        bg = median_background_rgb([make_frame(None), make_frame((4, 4)), make_frame(None)])
        cur = make_frame((3, 3))
        mask = subtract_background_mask_rgb(cur, bg, hsv, diff_threshold=22)

        # Static yellow patch is suppressed; moving ball at (3,3) remains.
        self.assertEqual(mask[0][0], 0)
        self.assertEqual(mask[1][1], 0)
        self.assertEqual(mask[3][3], 1)

        cands = connected_components_from_binary_mask(mask, min_area_px=1)
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].bbox_xyxy, (3.0, 3.0, 4.0, 4.0))

    def test_size_filtering_with_homography(self) -> None:
        h = FieldHomography.from_scale(0.01)  # 0.15m ball -> ~15px
        good = CVCandidate(bbox_xyxy=(100.0, 100.0, 116.0, 116.0), area_px=200, fill_ratio=0.78, confidence=0.7)
        too_small = CVCandidate(bbox_xyxy=(100.0, 100.0, 104.0, 104.0), area_px=12, fill_ratio=0.75, confidence=0.5)
        too_big = CVCandidate(bbox_xyxy=(100.0, 100.0, 200.0, 200.0), area_px=8000, fill_ratio=0.80, confidence=0.7)
        kept = filter_by_expected_size([good, too_small, too_big], h, (0.15, 0.15, 0.15), CVFilterConfig())
        self.assertEqual(kept, [good])

    def test_cross_check_boosts_and_adds_fallback(self) -> None:
        cv_match = CVCandidate(bbox_xyxy=(10.0, 10.0, 30.0, 30.0), area_px=300, fill_ratio=0.75, confidence=0.6)
        cv_extra = CVCandidate(bbox_xyxy=(200.0, 200.0, 220.0, 220.0), area_px=300, fill_ratio=0.75, confidence=0.55)
        fused = cross_check_detections(
            detector_boxes=[(11.0, 11.0, 31.0, 31.0)],
            detector_confs=[0.70],
            cv_candidates=[cv_match, cv_extra],
            base_source_mode="zero-shot",
            enable_fallback=True,
        )
        modes = {item[2] for item in fused}
        self.assertIn("zero-shot+cv", modes)
        self.assertIn("cv-fallback", modes)
        confirmed = [item for item in fused if item[2] == "zero-shot+cv"][0]
        self.assertGreater(confirmed[1], 0.70)


class TestTracker(unittest.TestCase):
    def test_velocity_tracker_links_fast_projectile_with_zero_iou(self) -> None:
        tracker = VelocityKalmanTracker(max_missed_frames=5, max_center_dist_px=120.0)
        # Ball moves +40 px/frame right (box width is 20px, so zero IoU between frames!).
        t0 = tracker.update(0, [((10.0, 100.0, 30.0, 120.0), 0.9, "yolo")])
        t1 = tracker.update(1, [((50.0, 100.0, 70.0, 120.0), 0.9, "yolo")])
        t2 = tracker.update(2, [((90.0, 100.0, 110.0, 120.0), 0.9, "yolo")])
        # Brief 1-frame occlusion on frame 3, reappears at predicted x=170 on frame 4.
        t3 = tracker.update(3, [])
        t4 = tracker.update(4, [((170.0, 100.0, 190.0, 120.0), 0.85, "yolo")])

        self.assertEqual(len(t3), 0)
        ids = [t0[0].track_id, t1[0].track_id, t2[0].track_id, t4[0].track_id]
        self.assertEqual(len(set(ids)), 1, f"Expected single stable track ID, got {ids}")
        self.assertAlmostEqual(t2[0].vx, 24.0, delta=20.0)

    def test_bytetrack_adapter_falls_back_cleanly(self) -> None:
        adapter = ByteTrackAdapter(frame_rate=30.0)
        tracks = adapter.update(0, [((10.0, 10.0, 30.0, 30.0), 0.8, "zero-shot")])
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].source_mode, "zero-shot")


class TestDetectorFactory(unittest.TestCase):
    def test_factory_modes_without_gpu(self) -> None:
        cfg = load_game_piece_config(REPO_ROOT / "contracts" / "game_piece.json")
        zs = create_detector("zero-shot", cfg)
        yolo = create_detector("yolo", cfg, weights="dummy.pt")
        self.assertIsInstance(zs, ZeroShotYOLOE26Detector)
        self.assertIsInstance(yolo, TiledYOLODetector)
        with self.assertRaises(ValueError):
            create_detector("yolo", cfg)


class TestSchemaAndExampleFile(unittest.TestCase):
    def test_example_jsonl_valid_and_compatible_with_part4(self) -> None:
        example_path = REPO_ROOT / "contracts" / "pieces.example.jsonl"
        self.assertTrue(example_path.exists())
        records = load_pieces_jsonl(example_path)
        self.assertGreaterEqual(len(records), 5)

        # Cross-check compatibility with part4_logic.models.PieceObs if available.
        from part4_logic.models import PieceObs

        for rec in records:
            obs = PieceObs.from_dict(rec.to_dict())
            self.assertEqual(obs.frame, rec.frame)
            self.assertEqual(obs.piece_track_id, rec.piece_track_id)
            self.assertEqual(obs.source_mode, rec.source_mode)

    def test_write_and_validate_roundtrip(self) -> None:
        rec = PieceRecord(
            frame=10,
            match_time_s=0.3333,
            piece_track_id=3,
            bbox_xyxy=(100.0, 200.0, 130.0, 230.0),
            center_xy=(115.0, 215.0),
            x_m=4.5,
            y_m=4.0,
            confidence=0.92,
            source_mode="yolo+cv",
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pieces.jsonl"
            written = write_pieces_jsonl([rec], out)
            self.assertEqual(written, 1)
            loaded = load_pieces_jsonl(out)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].piece_track_id, 3)

    def test_invalid_record_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_piece_record({"frame": 0, "match_time_s": 0.0})


if __name__ == "__main__":
    unittest.main()
