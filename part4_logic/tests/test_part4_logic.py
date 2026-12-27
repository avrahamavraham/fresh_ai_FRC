"""Unit tests for Part 4 deterministic scouting logic, SQLite storage, and TBA diff."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from part4_logic.db import ScoutDatabase
from part4_logic.models import load_game_piece, load_pieces_jsonl
from part4_logic.state_machine import MatchProcessor
from part4_logic.tests.mock_data import generate_mock_match
from part4_logic.validate_tba import compare_scores, extract_tba_counts, format_report

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GAME_PIECE_PATH = REPO_ROOT / "contracts" / "game_piece.json"
PIECES_EXAMPLE_PATH = REPO_ROOT / "contracts" / "pieces.example.jsonl"


class TestPart4Logic(unittest.TestCase):
    def setUp(self) -> None:
        self.game_piece = load_game_piece(GAME_PIECE_PATH)
        self.match_key, self.robots, self.pieces, self.windows, self.mock_tba = generate_mock_match()
        self.processor = MatchProcessor()
        self.events = self.processor.run_match(
            self.match_key,
            self.robots,
            self.pieces,
            self.game_piece,
            active_windows=self.windows,
        )

    def _by_piece(self, pid: int):
        return [e for e in self.events if e.piece_track_id == pid]

    def test_possession_and_direct_score_auto(self) -> None:
        ev = self._by_piece(101)
        types = [e.event_type for e in ev]
        self.assertEqual(types, ["pickup", "release", "score"])
        self.assertEqual(ev[0].team_number, 254)
        self.assertEqual(ev[-1].period, "auto")
        self.assertEqual(ev[-1].target_zone, "blue_hub_top_opening")
        self.assertEqual(ev[-1].scored, 1)

    def test_launch_attribution_and_parabolic_score_teleop(self) -> None:
        ev = self._by_piece(102)
        types = [e.event_type for e in ev]
        self.assertEqual(types, ["shot_launched", "score"])
        self.assertEqual(ev[0].team_number, 254)
        self.assertEqual(ev[1].period, "teleop")
        self.assertEqual(ev[1].target_zone, "blue_hub_top_opening")
        self.assertEqual(ev[1].scored, 1)

    def test_miss_detected(self) -> None:
        ev = self._by_piece(103)
        types = [e.event_type for e in ev]
        self.assertEqual(types, ["pickup", "release", "miss"])
        self.assertEqual(ev[-1].team_number, 1678)
        self.assertEqual(ev[-1].scored, 0)

    def test_inactive_window_blocks_scoring(self) -> None:
        ev104 = self._by_piece(104)
        self.assertEqual([e.event_type for e in ev104], ["pickup", "score_inactive"])
        self.assertEqual(ev104[-1].scored, 0)

        ev105 = self._by_piece(105)
        self.assertEqual([e.event_type for e in ev105], ["pickup", "score"])
        self.assertEqual(ev105[-1].scored, 1)

    def test_sqlite_storage_csv_export_and_tba_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "scout.db"
            csv_path = Path(tmp) / "events.csv"
            with ScoutDatabase(db_path) as db:
                db.upsert_match(self.match_key, game_piece=self.game_piece.name, replace_data=True)
                n_pos = db.insert_robot_positions(self.match_key, self.robots)
                n_ev = db.insert_events(self.events)
                self.assertEqual(n_pos, len(self.robots))
                self.assertEqual(n_ev, len(self.events))

                scores = db.get_alliance_period_scores(self.match_key)
                self.assertEqual(scores["blue"], {"auto": 1, "teleop": 1, "total": 2})
                self.assertEqual(scores["red"], {"auto": 0, "teleop": 1, "total": 1})

                exported = db.export_events_csv(csv_path, match_key=self.match_key)
                self.assertEqual(exported, len(self.events))

            # Verify CSV header & row count
            with csv_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(self.events))
            self.assertIn("target_zone", rows[0])
            self.assertIn("scored", rows[0])

            # Verify TBA diff calculation
            official = extract_tba_counts(self.mock_tba)
            comp = compare_scores(scores, official)
            # Blue matches exactly (0% error)
            self.assertEqual(comp["alliances"]["blue"]["total"]["error_pct"], 0.0)
            # Red teleop: pred=1 vs tba=2 -> 50.0% error
            self.assertEqual(comp["alliances"]["red"]["teleop"]["error_pct"], 50.0)
            # Match-wide teleop: pred=2 vs tba=3 -> 33.33% error
            self.assertEqual(comp["periods"]["teleop"]["error_pct"], 33.33)
            # Match-wide auto: pred=1 vs tba=1 -> 0.0% error
            self.assertEqual(comp["periods"]["auto"]["error_pct"], 0.0)
            report = format_report(self.match_key, comp)
            self.assertIn("TBA Validation: 2026mock_qm1", report)

    def test_contract_pieces_example_loads(self) -> None:
        if not PIECES_EXAMPLE_PATH.exists():
            self.skipTest("contracts/pieces.example.jsonl not present")
        rows = load_pieces_jsonl(PIECES_EXAMPLE_PATH)
        self.assertGreater(len(rows), 0)
        self.assertTrue(all(r.source_mode for r in rows))


if __name__ == "__main__":
    unittest.main()
