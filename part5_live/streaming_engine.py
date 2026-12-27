"""In-memory streaming wrapper around part4_logic's MatchProcessor & ScoutDatabase.

Keeps stdlib-only dependencies so live event processing logic can be unit-tested
completely offline without OpenCV, PyTorch, or Ultralytics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from part4_logic.db import ScoutDatabase
from part4_logic.models import ActiveWindow, GamePieceConfig, MatchEvent, PieceObs, RobotObs
from part4_logic.state_machine import MatchProcessor, StateMachineConfig


@dataclass(frozen=True)
class LiveSessionConfig:
    """Configuration for a single live-scouted match."""

    match_key: str
    db_path: str | Path = "scout.db"
    eval_every_frames: int = 10
    write_positions: bool = True
    position_sample_stride: int = 2
    export_csv_path: str | Path | None = None


class LiveScoutEngine:
    """Feeds frame-by-frame RobotObs & PieceObs into MatchProcessor and ScoutDatabase.

    Reuses ``part4_logic.state_machine.MatchProcessor`` without modifying it by
    evaluating the accumulated match observations periodically and deduplicating
    emitted events by ``(piece_track_id, event_type, target_zone)``.
    """

    def __init__(
        self,
        session: LiveSessionConfig,
        game_piece: GamePieceConfig,
        state_cfg: StateMachineConfig | None = None,
        active_windows: list[ActiveWindow] | None = None,
        on_event: Callable[[MatchEvent], None] | None = None,
    ) -> None:
        self.session = session
        self.game_piece = game_piece
        self.processor = MatchProcessor(config=state_cfg)
        self.active_windows = active_windows
        self.on_event = on_event

        self.db = ScoutDatabase(session.db_path)
        self.db.upsert_match(
            session.match_key,
            game_piece=game_piece.name,
            replace_data=True,
        )

        self._robots: list[RobotObs] = []
        self._pieces: list[PieceObs] = []
        self._seen_events: set[tuple[int, str, str | None]] = set()
        self._emitted_events: list[MatchEvent] = []
        self._frames_ingested: int = 0
        self._closed: bool = False

    def ingest_frame(
        self,
        robots: list[RobotObs],
        pieces: list[PieceObs],
    ) -> list[MatchEvent]:
        """Ingest one processed frame and return any newly emitted MatchEvents."""
        if self._closed:
            raise RuntimeError("LiveScoutEngine is already finalized/closed.")

        self._robots.extend(robots)
        self._pieces.extend(pieces)
        self._frames_ingested += 1

        if (
            self.session.write_positions
            and robots
            and (self._frames_ingested % max(1, self.session.position_sample_stride) == 0)
        ):
            self.db.insert_robot_positions(self.session.match_key, robots)

        if self._frames_ingested % max(1, self.session.eval_every_frames) == 0:
            return self._evaluate_and_emit()
        return []

    def _evaluate_and_emit(self) -> list[MatchEvent]:
        if not self._pieces:
            return []
        all_events = self.processor.run_match(
            match_key=self.session.match_key,
            robots=self._robots,
            pieces=self._pieces,
            game_piece=self.game_piece,
            active_windows=self.active_windows,
        )
        new_events: list[MatchEvent] = []
        for ev in all_events:
            dedup_key = (ev.piece_track_id, ev.event_type, ev.target_zone)
            if dedup_key in self._seen_events:
                continue
            self._seen_events.add(dedup_key)
            self._emitted_events.append(ev)
            new_events.append(ev)

        if new_events:
            self.db.insert_events(new_events)
            if self.on_event is not None:
                for ev in new_events:
                    self.on_event(ev)
        return new_events

    def live_summary(self) -> dict[str, dict[str, float]]:
        """Return live per-alliance counts and points from emitted events."""
        summary: dict[str, dict[str, float]] = {
            "blue": {"scored": 0, "points": 0.0, "misses": 0, "pickups": 0},
            "red": {"scored": 0, "points": 0.0, "misses": 0, "pickups": 0},
        }
        for ev in self._emitted_events:
            side = ev.alliance if ev.alliance in summary else None
            if side is None:
                continue
            if ev.event_type == "pickup":
                summary[side]["pickups"] += 1
            elif ev.event_type == "miss":
                summary[side]["misses"] += 1
            if ev.scored == 1:
                summary[side]["scored"] += 1
                summary[side]["points"] += ev.points
        return summary

    def per_team_scores(self) -> dict[int, dict[str, float]]:
        """Return live scored counts and points keyed by team number."""
        teams: dict[int, dict[str, float]] = {}
        for ev in self._emitted_events:
            if ev.team_number <= 0:
                continue
            row = teams.setdefault(
                ev.team_number,
                {"scored": 0, "points": 0.0, "misses": 0, "pickups": 0},
            )
            if ev.event_type == "pickup":
                row["pickups"] += 1
            elif ev.event_type == "miss":
                row["misses"] += 1
            if ev.scored == 1:
                row["scored"] += 1
                row["points"] += ev.points
        return dict(sorted(teams.items()))

    def finalize(self) -> list[MatchEvent]:
        """Run a final pass over all ingested observations, export CSV if set, and close DB."""
        if self._closed:
            return []
        new_events = self._evaluate_and_emit()
        if self.session.export_csv_path is not None:
            self.db.export_events_csv(self.session.export_csv_path, match_key=self.session.match_key)
        self.db.close()
        self._closed = True
        return new_events

    def close(self) -> None:
        if not self._closed:
            self.db.close()
            self._closed = True

    def __enter__(self) -> "LiveScoutEngine":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.finalize()
