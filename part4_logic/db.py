"""SQLite database storage (`scout.db`) and CSV export helper for Part 4."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import Iterable

from part4_logic.models import MatchEvent, RobotObs

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS matches (
    match_key TEXT PRIMARY KEY,
    event_key TEXT,
    game_piece TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS robot_positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_key TEXT NOT NULL,
    frame INTEGER NOT NULL,
    match_time_s REAL NOT NULL,
    period TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    team_number INTEGER NOT NULL,
    alliance TEXT NOT NULL,
    x_m REAL NOT NULL,
    y_m REAL NOT NULL,
    confidence REAL NOT NULL,
    FOREIGN KEY (match_key) REFERENCES matches (match_key)
);

CREATE INDEX IF NOT EXISTS idx_robot_positions_match
    ON robot_positions (match_key, frame);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_key TEXT NOT NULL,
    team_number INTEGER NOT NULL,
    alliance TEXT NOT NULL,
    match_time_s REAL NOT NULL,
    period TEXT NOT NULL,
    event_type TEXT NOT NULL,
    target_zone TEXT,
    x_m REAL NOT NULL,
    y_m REAL NOT NULL,
    confidence REAL NOT NULL,
    scored INTEGER NOT NULL CHECK (scored IN (0, 1)),
    piece_track_id INTEGER,
    points REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (match_key) REFERENCES matches (match_key)
);

CREATE INDEX IF NOT EXISTS idx_events_match_alliance
    ON events (match_key, alliance, period);
"""

CSV_COLUMNS = [
    "match_key",
    "team_number",
    "alliance",
    "match_time_s",
    "period",
    "event_type",
    "target_zone",
    "x_m",
    "y_m",
    "confidence",
    "scored",
    "piece_track_id",
    "points",
]


class ScoutDatabase:
    """Thin stdlib sqlite3 wrapper for match metadata, robot positions, and scouting events."""

    def __init__(self, db_path: str | Path = "scout.db") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "ScoutDatabase":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def upsert_match(
        self,
        match_key: str,
        event_key: str | None = None,
        game_piece: str | None = None,
        replace_data: bool = False,
    ) -> None:
        if event_key is None and "_" in match_key:
            event_key = match_key.split("_", 1)[0]
        self.conn.execute(
            """
            INSERT INTO matches (match_key, event_key, game_piece)
            VALUES (?, ?, ?)
            ON CONFLICT(match_key) DO UPDATE SET
                event_key = excluded.event_key,
                game_piece = excluded.game_piece
            """,
            (match_key, event_key, game_piece),
        )
        if replace_data:
            self.conn.execute("DELETE FROM robot_positions WHERE match_key = ?", (match_key,))
            self.conn.execute("DELETE FROM events WHERE match_key = ?", (match_key,))
        self.conn.commit()

    def insert_robot_positions(self, match_key: str, robots: Iterable[RobotObs]) -> int:
        rows = [
            (
                match_key,
                r.frame,
                r.match_time_s,
                r.period,
                r.track_id,
                r.team_number,
                r.alliance,
                r.x_m,
                r.y_m,
                r.confidence,
            )
            for r in robots
        ]
        self.conn.executemany(
            """
            INSERT INTO robot_positions (
                match_key, frame, match_time_s, period, track_id,
                team_number, alliance, x_m, y_m, confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()
        return len(rows)

    def insert_events(self, events: Iterable[MatchEvent]) -> int:
        rows = [
            (
                e.match_key,
                e.team_number,
                e.alliance,
                e.match_time_s,
                e.period,
                e.event_type,
                e.target_zone,
                e.x_m,
                e.y_m,
                e.confidence,
                e.scored,
                e.piece_track_id,
                e.points,
            )
            for e in events
        ]
        self.conn.executemany(
            """
            INSERT INTO events (
                match_key, team_number, alliance, match_time_s, period,
                event_type, target_zone, x_m, y_m, confidence, scored,
                piece_track_id, points
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()
        return len(rows)

    def get_alliance_period_scores(self, match_key: str) -> dict[str, dict[str, int]]:
        """Sum scored event counts per alliance and period (auto/teleop)."""
        result: dict[str, dict[str, int]] = {
            "blue": {"auto": 0, "teleop": 0, "total": 0},
            "red": {"auto": 0, "teleop": 0, "total": 0},
        }
        cur = self.conn.execute(
            """
            SELECT alliance, period, SUM(scored) AS score_count
            FROM events
            WHERE match_key = ? AND scored = 1
            GROUP BY alliance, period
            """,
            (match_key,),
        )
        for row in cur.fetchall():
            alliance = str(row["alliance"]).lower()
            period = str(row["period"]).lower()
            count = int(row["score_count"] or 0)
            if alliance not in result:
                result[alliance] = {"auto": 0, "teleop": 0, "total": 0}
            result[alliance][period] = result[alliance].get(period, 0) + count
            result[alliance]["total"] += count
        return result

    def export_events_csv(self, out_path: str | Path, match_key: str | None = None) -> int:
        """Export events table (or a single match) to CSV and return row count."""
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if match_key:
            cur = self.conn.execute(
                f"SELECT {', '.join(CSV_COLUMNS)} FROM events WHERE match_key = ? ORDER BY match_time_s, id",
                (match_key,),
            )
        else:
            cur = self.conn.execute(
                f"SELECT {', '.join(CSV_COLUMNS)} FROM events ORDER BY match_key, match_time_s, id"
            )
        rows = cur.fetchall()
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_COLUMNS)
            for row in rows:
                writer.writerow([row[col] for col in CSV_COLUMNS])
        return len(rows)
