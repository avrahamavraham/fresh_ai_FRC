"""CPU-only stdlib unit tests for part2_robots."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from part2_robots.alliance import (
    TrackAllianceVoter,
    classify_hsv_pixels,
    lower_third_bbox,
    rgb_to_opencv_hsv,
)
from part2_robots.clock_sync import ClockConfig, MatchClockSynchronizer, parse_timer_text
from part2_robots.homography import (
    FieldHomography,
    bbox_bottom_center,
    default_frc_field_corners_m,
)
from part2_robots.schema import (
    RobotRecord,
    load_robots_jsonl,
    validate_robot_record,
    write_robots_jsonl,
)
from part2_robots.tba_binding import bind_tracklets_to_teams, parse_tba_match_json
from part2_robots.tracker import Detection, IoUTrackerFallback
from part4_logic.models import load_robots_jsonl as load_robots_part4

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_JSONL = REPO_ROOT / "contracts" / "robots.example.jsonl"


class TestHomography(unittest.TestCase):
    def test_four_corner_perspective_exact_and_bottom_center(self) -> None:
        # Trapezoidal broadcast view of a 16.54m x 8.21m FRC field.
        field_pts = default_frc_field_corners_m(16.54, 8.21)
        pixel_pts = [(120.0, 920.0), (1800.0, 920.0), (1540.0, 260.0), (380.0, 260.0)]

        h = FieldHomography.from_point_pairs(pixel_pts, field_pts)
        rmse, max_err = h.reprojection_error_m(pixel_pts, field_pts)
        self.assertLess(rmse, 1e-6)
        self.assertLess(max_err, 1e-6)

        # Round-trip interior point.
        target = (8.27, 4.105)
        u, v = h.to_pixel(*target)
        rx, ry = h.to_field(u, v)
        self.assertAlmostEqual(rx, target[0], places=5)
        self.assertAlmostEqual(ry, target[1], places=5)

        # Bottom-center of bbox must map identically to ((x1+x2)/2, y2).
        bbox = (u - 40.0, v - 110.0, u + 40.0, v)
        bc_u, bc_v = bbox_bottom_center(bbox)
        self.assertAlmostEqual(bc_u, u, places=6)
        self.assertAlmostEqual(bc_v, v, places=6)
        bx, by = h.project_bbox_bottom_center(bbox)
        self.assertAlmostEqual(bx, target[0], places=5)
        self.assertAlmostEqual(by, target[1], places=5)

    def test_six_point_overdetermined_and_json_roundtrip(self) -> None:
        true_h = FieldHomography.from_matrix(
            [
                [0.011, 0.0004, -1.2],
                [-0.0002, -0.012, 10.5],
                [0.00008, -0.00015, 1.0],
            ]
        )
        field_pts = [
            (0.0, 0.0),
            (8.27, 0.0),
            (16.54, 0.0),
            (16.54, 8.21),
            (8.27, 8.21),
            (0.0, 8.21),
        ]
        pixel_pts = [true_h.to_pixel(x, y) for x, y in field_pts]
        fitted = FieldHomography.from_point_pairs(pixel_pts, field_pts)
        rmse, _ = fitted.reprojection_error_m(pixel_pts, field_pts)
        self.assertLess(rmse, 1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "homography.json"
            fitted.to_json(path, pixel_points=pixel_pts, field_points=field_pts)
            reloaded = FieldHomography.from_json(path)
            px, py = reloaded.to_field(*pixel_pts[2])
            self.assertAlmostEqual(px, field_pts[2][0], places=4)
            self.assertAlmostEqual(py, field_pts[2][1], places=4)

    def test_rejects_fewer_than_four_points(self) -> None:
        with self.assertRaises(ValueError):
            FieldHomography.from_point_pairs([(0, 0), (1, 0), (1, 1)], [(0, 0), (1, 0), (1, 1)])


class TestAllianceClassification(unittest.TestCase):
    def test_lower_third_bbox_clamped(self) -> None:
        x1, y1, x2, y2 = lower_third_bbox((100.0, 300.0, 200.0, 600.0), frame_shape=(1080, 1920))
        self.assertEqual((x1, y1, x2, y2), (100, 500, 200, 600))

    def test_red_wraparound_and_blue(self) -> None:
        # Red pixels near both H=0 and H=179 (wrap-around).
        red_pixels = [rgb_to_opencv_hsv(220, 25, 25)] * 10 + [(175, 220, 200)] * 10 + [(0, 0, 120)] * 20
        label, red_frac, blue_frac = classify_hsv_pixels(red_pixels)
        self.assertEqual(label, "red")
        self.assertAlmostEqual(red_frac, 0.5, places=4)
        self.assertAlmostEqual(blue_frac, 0.0, places=4)

        blue_pixels = [rgb_to_opencv_hsv(20, 60, 230)] * 15 + [(0, 0, 100)] * 25
        label, red_frac, blue_frac = classify_hsv_pixels(blue_pixels)
        self.assertEqual(label, "blue")
        self.assertGreater(blue_frac, 0.3)
        self.assertAlmostEqual(red_frac, 0.0, places=4)

    def test_ambiguous_or_neutral_is_unknown(self) -> None:
        neutral = [(0, 10, 180)] * 30
        label, _, _ = classify_hsv_pixels(neutral)
        self.assertEqual(label, "unknown")

        tie = [(0, 220, 220)] * 10 + [(115, 220, 220)] * 10
        label, _, _ = classify_hsv_pixels(tie)
        self.assertEqual(label, "unknown")

    def test_voter_smooths_brief_flip(self) -> None:
        voter = TrackAllianceVoter(min_votes=2)
        self.assertEqual(voter.update(7, "blue"), "unknown")
        self.assertEqual(voter.update(7, "blue"), "blue")
        self.assertEqual(voter.update(7, "red"), "blue")
        self.assertEqual(voter.update(7, "unknown"), "blue")


class TestClockSync(unittest.TestCase):
    def test_parse_timer_text(self) -> None:
        self.assertEqual(parse_timer_text("2:15"), 135)
        self.assertEqual(parse_timer_text("0:08"), 8)
        self.assertEqual(parse_timer_text(" 14 "), 14)
        self.assertEqual(parse_timer_text("O:O5"), 5)
        self.assertIsNone(parse_timer_text("MATCH"))

    def test_handles_auto_pause_teleop(self) -> None:
        sync = MatchClockSynchronizer(
            fps=30.0,
            config=ClockConfig(auto_duration_s=15.0, teleop_duration_s=135.0, pause_hold_s=0.5),
        )
        t0, p0 = sync.update(0, 15)
        self.assertEqual((t0, p0), (0.0, "auto"))

        t1, p1 = sync.update(300, 5)
        self.assertEqual((t1, p1), (10.0, "auto"))

        # Hits 0:00 and holds during auto-to-teleop broadcast pause.
        t2, p2 = sync.update(450, 0)
        self.assertEqual(t2, 15.0)
        t3, p3 = sync.update(480, 0)
        self.assertEqual((t3, p3), (15.0, "pause"))

        # Still paused 2s later -> match_time_s stays frozen at 15.0.
        t4, p4 = sync.update(540, 0)
        self.assertEqual((t4, p4), (15.0, "pause"))

        # Teleop starts at 2:15 (135s remaining).
        t5, p5 = sync.update(570, 135)
        self.assertEqual((t5, p5), (15.0, "teleop"))

        t6, p6 = sync.update(870, 125)
        self.assertEqual((t6, p6), (25.0, "teleop"))


class TestTBABinding(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_tba = {
            "key": "2026casj_qm1",
            "alliances": {
                "red": {"team_keys": ["frc1323", "frc4414", "frc2056"]},
                "blue": {"team_keys": ["frc254", "frc1678", "frc2910"]},
            },
        }
        self.roster = parse_tba_match_json(self.mock_tba)

    def test_parse_tba_match_json(self) -> None:
        self.assertEqual(self.roster.match_key, "2026casj_qm1")
        self.assertEqual(self.roster.red_teams, (1323, 4414, 2056))
        self.assertEqual(self.roster.blue_teams, (254, 1678, 2910))

    def test_bind_tracklets_default_orientation(self) -> None:
        starts = [
            # Blue stations descending Y: 1->high, 2->mid, 3->low
            {"track_id": 10, "alliance": "blue", "x_m": 1.2, "y_m": 1.4, "obs_count": 100},
            {"track_id": 11, "alliance": "blue", "x_m": 1.2, "y_m": 6.8, "obs_count": 120},
            {"track_id": 12, "alliance": "blue", "x_m": 1.2, "y_m": 4.1, "obs_count": 90},
            # Red stations ascending Y: 1->low, 2->mid, 3->high
            {"track_id": 20, "alliance": "red", "x_m": 15.2, "y_m": 1.3, "obs_count": 110},
            {"track_id": 21, "alliance": "red", "x_m": 15.2, "y_m": 4.2, "obs_count": 95},
            {"track_id": 22, "alliance": "red", "x_m": 15.2, "y_m": 6.9, "obs_count": 105},
        ]
        mapping = bind_tracklets_to_teams(starts, self.roster)
        self.assertEqual(mapping[11], 254)   # Blue 1 (high Y)
        self.assertEqual(mapping[12], 1678)  # Blue 2 (mid Y)
        self.assertEqual(mapping[10], 2910)  # Blue 3 (low Y)
        self.assertEqual(mapping[20], 1323)  # Red 1 (low Y)
        self.assertEqual(mapping[21], 4414)  # Red 2 (mid Y)
        self.assertEqual(mapping[22], 2056)  # Red 3 (high Y)

    def test_bind_prefers_longest_tracklets_when_more_than_three(self) -> None:
        starts = [
            {"track_id": 1, "alliance": "blue", "x_m": 1.2, "y_m": 6.9, "obs_count": 200},
            {"track_id": 2, "alliance": "blue", "x_m": 1.2, "y_m": 4.0, "obs_count": 180},
            {"track_id": 3, "alliance": "blue", "x_m": 1.2, "y_m": 1.5, "obs_count": 170},
            {"track_id": 99, "alliance": "blue", "x_m": 1.2, "y_m": 6.8, "obs_count": 4},
        ]
        mapping = bind_tracklets_to_teams(starts, self.roster)
        self.assertIn(1, mapping)
        self.assertIn(2, mapping)
        self.assertIn(3, mapping)
        self.assertNotIn(99, mapping)


class TestSchemaAndTracker(unittest.TestCase):
    def test_example_jsonl_valid_and_part4_compatible(self) -> None:
        records = load_robots_jsonl(EXAMPLE_JSONL)
        self.assertGreaterEqual(len(records), 6)

        part4_rows = load_robots_part4(EXAMPLE_JSONL)
        self.assertEqual(len(records), len(part4_rows))
        self.assertEqual(records[0].team_number, part4_rows[0].team_number)

    def test_roundtrip_and_invalid_record(self) -> None:
        rec = RobotRecord(
            frame=10,
            match_time_s=0.3333,
            period="auto",
            track_id=1,
            team_number=254,
            alliance="blue",
            bbox_xyxy=(100.0, 200.0, 180.0, 320.0),
            x_m=2.5,
            y_m=6.1,
            confidence=0.91,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "robots.jsonl"
            write_robots_jsonl([rec], path)
            loaded = load_robots_jsonl(path)
            self.assertEqual(loaded, [rec])

        bad = json.loads(rec.to_json())
        bad["alliance"] = "green"
        with self.assertRaises(ValueError):
            validate_robot_record(bad)

    def test_iou_tracker_with_camera_pan_shift(self) -> None:
        trk = IoUTrackerFallback(iou_threshold=0.3)
        r0 = trk.update([Detection(bbox_xyxy=(100.0, 200.0, 180.0, 300.0), confidence=0.9)])
        self.assertEqual(len(r0), 1)
        tid = r0[0].track_id

        # Simulate a 90px camera pan right where robot moves along with the frame.
        r1 = trk.update(
            [Detection(bbox_xyxy=(190.0, 200.0, 270.0, 300.0), confidence=0.9)],
            cam_shift_xy=(90.0, 0.0),
        )
        self.assertEqual(r1[0].track_id, tid)


if __name__ == "__main__":
    unittest.main()
