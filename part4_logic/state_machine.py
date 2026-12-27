"""Deterministic possession attribution and scoring/miss state machine (no ML)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from part4_logic.models import (
    ActiveWindow,
    GamePieceConfig,
    MatchEvent,
    PieceObs,
    RobotObs,
    ScoringZone,
)
from part4_logic.physics import (
    bbox_overlap_ratio,
    dist_2d,
    expand_bbox,
    point_in_bbox,
    point_in_scoring_zone,
    point_to_bbox_distance,
    predict_ballistic_zone_hit,
)


@dataclass
class StateMachineConfig:
    possession_frames: int = 3
    robot_bbox_pad_ratio: float = 0.22
    robot_bbox_pad_px: float = 12.0
    min_overlap_ratio: float = 0.15
    max_hold_dist_m: float = 0.85
    launch_radius_px: float = 120.0
    launch_radius_m: float = 1.6
    release_gap_frames: int = 2
    miss_timeout_s: float = 1.2
    zone_margin_m: float = 0.12
    parabola_horizon_s: float = 0.90
    parabola_dt_s: float = 0.04


@dataclass
class _PieceTrackState:
    piece_track_id: int
    state: str = "unowned"  # "unowned" | "possessed" | "in_flight" | "scored" | "missed"
    owner_team: int | None = None
    owner_alliance: str | None = None
    owner_period: str = "teleop"
    hold_candidate_team: int | None = None
    hold_streak: int = 0
    absent_hold_frames: int = 0
    last_frame: int = -1
    last_time_s: float = 0.0
    last_x_m: float = 0.0
    last_y_m: float = 0.0
    last_conf: float = 0.0
    last_period: str = "teleop"
    launch_time_s: float | None = None
    checked_launch_attr: bool = False
    flight_samples: list[tuple[float, float, float, float | None]] = field(default_factory=list)


def is_zone_active(
    zone: ScoringZone,
    match_time_s: float,
    active_windows: list[ActiveWindow] | None,
) -> bool:
    """Return True if a scoring zone is active at match_time_s.

    If `active_windows` is None or empty, all zones default to active.
    If windows exist, a zone is active when any matching window has `active=True`
    and no matching window has `active=False`.
    """
    if not active_windows:
        return True
    matching = [w for w in active_windows if w.matches(zone, match_time_s)]
    if not matching:
        return False
    if any(not w.active for w in matching):
        return False
    return any(w.active for w in matching)


class MatchProcessor:
    """Processes frame-ordered robot and piece observations into deterministic MatchEvents."""

    def __init__(self, config: StateMachineConfig | None = None) -> None:
        self.cfg = config or StateMachineConfig()

    def _find_holding_robot(
        self, piece: PieceObs, robots: list[RobotObs]
    ) -> RobotObs | None:
        """Return the best overlapping/nearby robot holding `piece`, if any."""
        best: RobotObs | None = None
        best_score = -1.0
        for robot in robots:
            expanded = expand_bbox(
                robot.bbox_xyxy,
                pad_ratio=self.cfg.robot_bbox_pad_ratio,
                pad_px=self.cfg.robot_bbox_pad_px,
            )
            overlap = bbox_overlap_ratio(piece.bbox_xyxy, expanded)
            inside = point_in_bbox(piece.center_xy, expanded)
            d_m = dist_2d((piece.x_m, piece.y_m), (robot.x_m, robot.y_m))
            if not (overlap >= self.cfg.min_overlap_ratio or inside):
                continue
            if d_m > self.cfg.max_hold_dist_m:
                continue
            score = overlap + (0.25 if inside else 0.0) - 0.1 * d_m
            if score > best_score:
                best_score = score
                best = robot
        return best

    def _attribute_launch_robot(
        self, piece: PieceObs, robots: list[RobotObs]
    ) -> RobotObs | None:
        """Attribute a newly appeared projectile to the nearest robot bbox at tracklet start."""
        if not robots:
            return None
        best: RobotObs | None = None
        best_rank = float("inf")
        for robot in robots:
            expanded = expand_bbox(
                robot.bbox_xyxy,
                pad_ratio=self.cfg.robot_bbox_pad_ratio,
                pad_px=self.cfg.robot_bbox_pad_px,
            )
            px_dist = point_to_bbox_distance(piece.center_xy, expanded)
            m_dist = dist_2d((piece.x_m, piece.y_m), (robot.x_m, robot.y_m))
            if px_dist <= self.cfg.launch_radius_px or m_dist <= self.cfg.launch_radius_m:
                rank = px_dist + m_dist * 40.0
                if rank < best_rank:
                    best_rank = rank
                    best = robot
        return best

    def _find_direct_scoring_zone(
        self,
        piece: PieceObs,
        zones: list[ScoringZone],
        owner_alliance: str | None = None,
    ) -> ScoringZone | None:
        for zone in zones:
            if zone.points <= 0:
                continue
            if (
                owner_alliance
                and zone.alliance not in ("both", "neutral")
                and zone.alliance != owner_alliance
            ):
                continue
            if point_in_scoring_zone(
                piece.x_m,
                piece.y_m,
                zone,
                z_m=piece.z_m,
                margin_m=self.cfg.zone_margin_m,
            ):
                return zone
        return None

    def _resolve_zone_entry(
        self,
        match_key: str,
        st: _PieceTrackState,
        zone: ScoringZone,
        event_time_s: float,
        x_m: float,
        y_m: float,
        confidence: float,
        active_windows: list[ActiveWindow] | None,
    ) -> MatchEvent:
        active = is_zone_active(zone, event_time_s, active_windows)
        if active:
            st.state = "scored"
            return MatchEvent(
                match_key=match_key,
                team_number=st.owner_team or 0,
                alliance=st.owner_alliance or zone.alliance,
                match_time_s=event_time_s,
                period=st.owner_period,
                event_type="score",
                target_zone=zone.name,
                x_m=x_m,
                y_m=y_m,
                confidence=confidence,
                scored=1,
                piece_track_id=st.piece_track_id,
                points=zone.points,
            )
        st.state = "missed"
        return MatchEvent(
            match_key=match_key,
            team_number=st.owner_team or 0,
            alliance=st.owner_alliance or zone.alliance,
            match_time_s=event_time_s,
            period=st.owner_period,
            event_type="score_inactive",
            target_zone=zone.name,
            x_m=x_m,
            y_m=y_m,
            confidence=confidence,
            scored=0,
            piece_track_id=st.piece_track_id,
            points=0.0,
        )

    def run_match(
        self,
        match_key: str,
        robots: list[RobotObs],
        pieces: list[PieceObs],
        game_piece: GamePieceConfig,
        active_windows: list[ActiveWindow] | None = None,
    ) -> list[MatchEvent]:
        """Process a full match's observations and return ordered MatchEvents."""
        robots_by_frame: dict[int, list[RobotObs]] = defaultdict(list)
        for r in robots:
            robots_by_frame[r.frame].append(r)

        pieces_by_frame: dict[int, list[PieceObs]] = defaultdict(list)
        for p in pieces:
            pieces_by_frame[p.frame].append(p)

        all_frames = sorted(set(robots_by_frame.keys()) | set(pieces_by_frame.keys()))
        zones = game_piece.scoring_zones
        tracks: dict[int, _PieceTrackState] = {}
        events: list[MatchEvent] = []

        for frame in all_frames:
            frame_robots = robots_by_frame.get(frame, [])
            frame_pieces = pieces_by_frame.get(frame, [])
            frame_period = frame_robots[0].period if frame_robots else "teleop"

            for piece in frame_pieces:
                st = tracks.get(piece.piece_track_id)
                if st is None:
                    st = _PieceTrackState(piece_track_id=piece.piece_track_id)
                    tracks[piece.piece_track_id] = st

                if st.state in ("scored", "missed"):
                    continue

                st.last_frame = frame
                st.last_time_s = piece.match_time_s
                st.last_x_m = piece.x_m
                st.last_y_m = piece.y_m
                st.last_conf = piece.confidence
                st.last_period = frame_period

                holder = self._find_holding_robot(piece, frame_robots)

                # First observation of a tracklet: check if it's a freshly launched projectile
                if not st.checked_launch_attr:
                    st.checked_launch_attr = True
                    if holder is None:
                        launcher = self._attribute_launch_robot(piece, frame_robots)
                        if launcher is not None:
                            st.owner_team = launcher.team_number
                            st.owner_alliance = launcher.alliance
                            st.owner_period = launcher.period
                            st.state = "in_flight"
                            st.launch_time_s = piece.match_time_s
                            st.flight_samples.append(
                                (piece.match_time_s, piece.x_m, piece.y_m, piece.z_m)
                            )
                            events.append(
                                MatchEvent(
                                    match_key=match_key,
                                    team_number=launcher.team_number,
                                    alliance=launcher.alliance,
                                    match_time_s=piece.match_time_s,
                                    period=launcher.period,
                                    event_type="shot_launched",
                                    target_zone=None,
                                    x_m=piece.x_m,
                                    y_m=piece.y_m,
                                    confidence=min(piece.confidence, launcher.confidence),
                                    scored=0,
                                    piece_track_id=piece.piece_track_id,
                                )
                            )
                            direct_zone = self._find_direct_scoring_zone(
                                piece, zones, st.owner_alliance
                            )
                            if direct_zone is not None:
                                events.append(
                                    self._resolve_zone_entry(
                                        match_key,
                                        st,
                                        direct_zone,
                                        piece.match_time_s,
                                        piece.x_m,
                                        piece.y_m,
                                        piece.confidence,
                                        active_windows,
                                    )
                                )
                            continue

                if st.state == "unowned":
                    if holder is not None:
                        if st.hold_candidate_team == holder.team_number:
                            st.hold_streak += 1
                        else:
                            st.hold_candidate_team = holder.team_number
                            st.hold_streak = 1
                        if st.hold_streak >= self.cfg.possession_frames:
                            st.state = "possessed"
                            st.owner_team = holder.team_number
                            st.owner_alliance = holder.alliance
                            st.owner_period = holder.period
                            st.absent_hold_frames = 0
                            events.append(
                                MatchEvent(
                                    match_key=match_key,
                                    team_number=holder.team_number,
                                    alliance=holder.alliance,
                                    match_time_s=piece.match_time_s,
                                    period=holder.period,
                                    event_type="pickup",
                                    target_zone=None,
                                    x_m=piece.x_m,
                                    y_m=piece.y_m,
                                    confidence=min(piece.confidence, holder.confidence),
                                    scored=0,
                                    piece_track_id=piece.piece_track_id,
                                )
                            )
                    else:
                        st.hold_candidate_team = None
                        st.hold_streak = 0

                elif st.state == "possessed":
                    # Support placed scoring while still near the robot
                    direct_zone = self._find_direct_scoring_zone(piece, zones, st.owner_alliance)
                    if direct_zone is not None:
                        events.append(
                            self._resolve_zone_entry(
                                match_key,
                                st,
                                direct_zone,
                                piece.match_time_s,
                                piece.x_m,
                                piece.y_m,
                                piece.confidence,
                                active_windows,
                            )
                        )
                        continue

                    if holder is not None and holder.team_number == st.owner_team:
                        st.absent_hold_frames = 0
                    else:
                        st.absent_hold_frames += 1
                        if st.absent_hold_frames >= self.cfg.release_gap_frames:
                            st.state = "in_flight"
                            st.launch_time_s = piece.match_time_s
                            st.flight_samples = [
                                (piece.match_time_s, piece.x_m, piece.y_m, piece.z_m)
                            ]
                            events.append(
                                MatchEvent(
                                    match_key=match_key,
                                    team_number=st.owner_team or 0,
                                    alliance=st.owner_alliance or "unknown",
                                    match_time_s=piece.match_time_s,
                                    period=st.owner_period,
                                    event_type="release",
                                    target_zone=None,
                                    x_m=piece.x_m,
                                    y_m=piece.y_m,
                                    confidence=piece.confidence,
                                    scored=0,
                                    piece_track_id=piece.piece_track_id,
                                )
                            )

                elif st.state == "in_flight":
                    st.flight_samples.append(
                        (piece.match_time_s, piece.x_m, piece.y_m, piece.z_m)
                    )
                    direct_zone = self._find_direct_scoring_zone(piece, zones, st.owner_alliance)
                    if direct_zone is not None:
                        events.append(
                            self._resolve_zone_entry(
                                match_key,
                                st,
                                direct_zone,
                                piece.match_time_s,
                                piece.x_m,
                                piece.y_m,
                                piece.confidence,
                                active_windows,
                            )
                        )
                        continue

                    if (
                        st.launch_time_s is not None
                        and piece.match_time_s - st.launch_time_s >= self.cfg.miss_timeout_s
                    ):
                        # Try ballistic extrapolation before marking as miss
                        candidate_zones = [
                            z
                            for z in zones
                            if z.points > 0
                            and (
                                st.owner_alliance is None
                                or z.alliance in ("both", "neutral")
                                or z.alliance == st.owner_alliance
                            )
                        ]
                        hit = predict_ballistic_zone_hit(
                            st.flight_samples,
                            candidate_zones,
                            horizon_s=self.cfg.parabola_horizon_s,
                            dt_s=self.cfg.parabola_dt_s,
                            margin_m=self.cfg.zone_margin_m,
                        )
                        if hit is not None:
                            z, t_hit, hx, hy, _hz = hit
                            events.append(
                                self._resolve_zone_entry(
                                    match_key,
                                    st,
                                    z,
                                    t_hit,
                                    hx,
                                    hy,
                                    round(st.last_conf * 0.9, 4),
                                    active_windows,
                                )
                            )
                        else:
                            st.state = "missed"
                            events.append(
                                MatchEvent(
                                    match_key=match_key,
                                    team_number=st.owner_team or 0,
                                    alliance=st.owner_alliance or "unknown",
                                    match_time_s=piece.match_time_s,
                                    period=st.owner_period,
                                    event_type="miss",
                                    target_zone=None,
                                    x_m=piece.x_m,
                                    y_m=piece.y_m,
                                    confidence=piece.confidence,
                                    scored=0,
                                    piece_track_id=piece.piece_track_id,
                                )
                            )

        # Finalize any still-in-flight tracks at end of match using parabolic fit -> score or miss
        for st in tracks.values():
            if st.state != "in_flight":
                continue
            candidate_zones = [
                z
                for z in zones
                if z.points > 0
                and (
                    st.owner_alliance is None
                    or z.alliance in ("both", "neutral")
                    or z.alliance == st.owner_alliance
                )
            ]
            hit = predict_ballistic_zone_hit(
                st.flight_samples,
                candidate_zones,
                horizon_s=self.cfg.parabola_horizon_s,
                dt_s=self.cfg.parabola_dt_s,
                margin_m=self.cfg.zone_margin_m,
            )
            if hit is not None:
                z, t_hit, hx, hy, _hz = hit
                events.append(
                    self._resolve_zone_entry(
                        match_key,
                        st,
                        z,
                        t_hit,
                        hx,
                        hy,
                        round(st.last_conf * 0.9, 4),
                        active_windows,
                    )
                )
            else:
                st.state = "missed"
                events.append(
                    MatchEvent(
                        match_key=match_key,
                        team_number=st.owner_team or 0,
                        alliance=st.owner_alliance or "unknown",
                        match_time_s=st.last_time_s,
                        period=st.owner_period,
                        event_type="miss",
                        target_zone=None,
                        x_m=st.last_x_m,
                        y_m=st.last_y_m,
                        confidence=st.last_conf,
                        scored=0,
                        piece_track_id=st.piece_track_id,
                    )
                )

        events.sort(key=lambda e: (e.match_time_s, e.piece_track_id, e.event_type))
        return events
