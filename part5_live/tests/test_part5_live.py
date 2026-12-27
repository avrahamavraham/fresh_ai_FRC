"""Offline stdlib-only unit tests for part5_live."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from part4_logic.db import ScoutDatabase
from part4_logic.models import GamePieceConfig, PieceObs, RobotObs, ScoringZone
from part5_live.streaming_engine import LiveScoutEngine, LiveSessionConfig
from part5_live.tba_schedule import (
    load_schedule_cache,
    parse_tba_event_matches_simple,
    save_schedule_cache,
)


def _reefscape_coral_config() -> GamePieceConfig:
    return GamePieceConfig(
        name="coral",
        shape="cylinder",
        dimensions_m=(0.1143, 0.1143, 0.3016),
        scoring_zones=[
            ScoringZone(
                name="blue_reef_coral",
                zone_type="cylinder",
                center_m=(4.49, 4.026, 0.90),
                alliance="blue",
                points=4.0,
                radius_m=0.95,
                height_m=1.80,
            ),
            ScoringZone(
                name="red_reef_coral",
                zone_type="cylinder",
                center_m=(13.06, 4.026, 0.90),
                alliance="red",
                points=4.0,
                radius_m=0.95,
                height_m=1.80,
            ),
        ],
    )


class TestTBAScheduleCache(unittest.TestCase):
    def test_parse_save_load_roundtrip(self) -> None:
        raw = [
            {
                "key": "2025isde1_qm1",
                "alliances": {
                    "red": {"team_keys": ["frc3211", "frc1690", "frc5990"]},
                    "blue": {"team_keys": ["frc5614", "frc5928", "frc2230"]},
                },
            }
        ]
        cache = parse_tba_event_matches_simple("2025isde1", raw)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "schedule_cache.json"
            save_schedule_cache(cache, out)
            loaded = load_schedule_cache(out)

        roster = loaded.get_roster("2025isde1_qm1")
        self.assertIsNotNone(roster)
        assert roster is not None
        self.assertEqual(roster.red_teams, (3211, 1690, 5990))
        self.assertEqual(roster.blue_teams, (5614, 5928, 2230))
        self.assertIsNone(loaded.get_roster("2025isde1_qm99"))


class TestLiveScoutEngine(unittest.TestCase):
    def test_streams_coral_pickup_and_score_into_sqlite_and_csv(self) -> None:
        gp = _reefscape_coral_config()
        seen_callbacks = []

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "scout.db"
            csv_path = Path(tmp) / "events.csv"
            session = LiveSessionConfig(
                match_key="2025isde1_qm1",
                db_path=db_path,
                eval_every_frames=3,
                export_csv_path=csv_path,
            )

            with LiveScoutEngine(session, gp, on_event=seen_callbacks.append) as engine:
                # 5 frames: robot 3211 (blue) holds coral near blue reef, then places inside
                for i in range(5):
                    t = round(i * 0.1, 2)
                    robot = RobotObs(
                        frame=i,
                        match_time_s=t,
                        period="auto",
                        track_id=1,
                        team_number=3211,
                        alliance="blue",
                        bbox_xyxy=(400.0, 400.0, 520.0, 520.0),
                        x_m=4.10,
                        y_m=4.00,
                        confidence=0.92,
                    )
                    piece = PieceObs(
                        frame=i,
                        match_time_s=t,
                        piece_track_id=10,
                        bbox_xyxy=(440.0, 440.0, 470.0, 470.0),
                        center_xy=(455.0, 455.0),
                        x_m=4.20 if i < 3 else 4.49,
                        y_m=4.02,
                        confidence=0.88,
                        source_mode="yolo",
                        z_m=0.80,
                    )
                    engine.ingest_frame([robot], [piece])

                engine.finalize()
                summary = engine.live_summary()
                teams = engine.per_team_scores()

            self.assertEqual(summary["blue"]["scored"], 1)
            self.assertEqual(summary["blue"]["points"], 4.0)
            self.assertIn(3211, teams)
            self.assertEqual(teams[3211]["scored"], 1)
            self.assertGreaterEqual(len(seen_callbacks), 1)

            # Confirm SQLite persisted events without duplicates
            with ScoutDatabase(db_path) as db:
                scores = db.get_alliance_period_scores("2025isde1_qm1")
                self.assertEqual(scores["blue"]["auto"], 1)
                self.assertEqual(scores["blue"]["total"], 1)

            # Confirm CSV exported
            self.assertTrue(csv_path.exists())
            with csv_path.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            scored_rows = [r for r in rows if r["scored"] == "1"]
            self.assertEqual(len(scored_rows), 1)
            self.assertEqual(scored_rows[0]["target_zone"], "blue_reef_coral")


if __name__ == "__main__":
    unittest.main()
