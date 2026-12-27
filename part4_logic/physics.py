"""Pure-stdlib geometry and trajectory helpers for Part 4."""

from __future__ import annotations

import math
from typing import Sequence

from part4_logic.models import ScoringZone


def expand_bbox(
    bbox_xyxy: tuple[float, float, float, float],
    pad_ratio: float = 0.18,
    pad_px: float = 0.0,
) -> tuple[float, float, float, float]:
    """Expand an xyxy bounding box by a fractional margin plus optional pixels."""
    x1, y1, x2, y2 = bbox_xyxy
    dx = (x2 - x1) * pad_ratio + pad_px
    dy = (y2 - y1) * pad_ratio + pad_px
    return (x1 - dx, y1 - dy, x2 + dx, y2 + dy)


def point_in_bbox(
    pt: tuple[float, float],
    bbox_xyxy: tuple[float, float, float, float],
) -> bool:
    x, y = pt
    x1, y1, x2, y2 = bbox_xyxy
    return x1 <= x <= x2 and y1 <= y <= y2


def bbox_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def bbox_overlap_ratio(
    piece_bbox: tuple[float, float, float, float],
    robot_bbox: tuple[float, float, float, float],
) -> float:
    """Fraction of piece_bbox area overlapping robot_bbox (IoA)."""
    pw = max(0.0, piece_bbox[2] - piece_bbox[0])
    ph = max(0.0, piece_bbox[3] - piece_bbox[1])
    area = pw * ph
    if area <= 0.0:
        return 0.0
    return bbox_intersection_area(piece_bbox, robot_bbox) / area


def point_to_bbox_distance(
    pt: tuple[float, float],
    bbox_xyxy: tuple[float, float, float, float],
) -> float:
    """Minimum Euclidean distance from a point to a bbox (0 if inside)."""
    x, y = pt
    x1, y1, x2, y2 = bbox_xyxy
    cx = min(max(x, x1), x2)
    cy = min(max(y, y1), y2)
    return math.hypot(x - cx, y - cy)


def dist_2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_in_scoring_zone(
    x_m: float,
    y_m: float,
    zone: ScoringZone,
    z_m: float | None = None,
    margin_m: float = 0.0,
) -> bool:
    """Check whether (x_m, y_m[, z_m]) lies inside a box or cylinder scoring zone."""
    cx, cy, cz = zone.center_m
    if zone.zone_type == "box":
        if zone.size_m is None:
            return False
        hx = zone.size_m[0] * 0.5 + margin_m
        hy = zone.size_m[1] * 0.5 + margin_m
        if not (abs(x_m - cx) <= hx and abs(y_m - cy) <= hy):
            return False
        if z_m is not None:
            hz = zone.size_m[2] * 0.5 + margin_m
            return abs(z_m - cz) <= hz
        return True

    if zone.zone_type == "cylinder":
        if zone.radius_m is None or zone.height_m is None:
            return False
        if math.hypot(x_m - cx, y_m - cy) > zone.radius_m + margin_m:
            return False
        if z_m is not None:
            hz = zone.height_m * 0.5 + margin_m
            return abs(z_m - cz) <= hz
        return True

    return False


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Solve Ax = b using Gaussian elimination with partial pivoting."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def fit_quadratic_1d(ts: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float] | None:
    """Fit y(t) = a*t^2 + b*t + c via ordinary least squares (needs >= 3 points)."""
    if len(ts) < 3 or len(ts) != len(ys):
        return None
    # Shift t to start at 0 for numerical stability
    t0 = ts[0]
    u = [t - t0 for t in ts]

    s0 = float(len(u))
    s1 = sum(x for x in u)
    s2 = sum(x * x for x in u)
    s3 = sum(x * x * x for x in u)
    s4 = sum(x * x * x * x for x in u)

    sy = sum(y for y in ys)
    suy = sum(x * y for x, y in zip(u, ys))
    su2y = sum(x * x * y for x, y in zip(u, ys))

    mat = [
        [s4, s3, s2],
        [s3, s2, s1],
        [s2, s1, s0],
    ]
    coeffs = _solve_linear_system(mat, [su2y, suy, sy])
    if coeffs is None:
        return None
    return (coeffs[0], coeffs[1], coeffs[2])


def fit_linear_1d(ts: Sequence[float], ys: Sequence[float]) -> tuple[float, float] | None:
    """Fit y(t) = m*t + b via ordinary least squares (needs >= 2 points)."""
    if len(ts) < 2 or len(ts) != len(ys):
        return None
    t0 = ts[0]
    u = [t - t0 for t in ts]
    n = float(len(u))
    sx = sum(u)
    sy = sum(ys)
    sxx = sum(x * x for x in u)
    sxy = sum(x * y for x, y in zip(u, ys))
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-12:
        return None
    m = (n * sxy - sx * sy) / denom
    b = (sy - m * sx) / n
    return (m, b)


def predict_ballistic_zone_hit(
    samples: Sequence[tuple[float, float, float, float | None]],
    zones: Sequence[ScoringZone],
    horizon_s: float = 0.85,
    dt_s: float = 0.04,
    margin_m: float = 0.10,
    min_r2_note: float | None = None,  # reserved for callers
) -> tuple[ScoringZone, float, float, float, float | None] | None:
    """Extrapolate a piece trajectory into scoring zones using a lightweight ballistic fit.

    Each sample is `(t_s, x_m, y_m, z_m_or_None)`.
    - XY motion is modeled as linear (constant horizontal velocity).
    - Z motion (when >= 3 Z samples exist) is modeled as quadratic (gravity parabola).
    Returns `(zone, hit_time_s, x_m, y_m, z_m_or_None)` for the first predicted hit, or None.
    """
    del min_r2_note
    if len(samples) < 3 or not zones:
        return None

    ts = [s[0] for s in samples]
    xs = [s[1] for s in samples]
    ys = [s[2] for s in samples]
    t0 = ts[0]
    t_last = ts[-1]

    fx = fit_linear_1d(ts, xs)
    fy = fit_linear_1d(ts, ys)
    if fx is None or fy is None:
        return None
    # Require noticeable velocity so stationary objects aren't extrapolated as shots
    speed_xy = math.hypot(fx[0], fy[0])
    if speed_xy < 0.35:
        return None

    z_samples = [(s[0], s[3]) for s in samples if s[3] is not None]
    fz: tuple[float, float, float] | None = None
    if len(z_samples) >= 3:
        z_ts = [p[0] for p in z_samples]
        z_vals = [p[1] for p in z_samples]
        fz = fit_quadratic_1d(z_ts, z_vals)
        # Only accept plausible downward/near-zero curvature (reject wild noise)
        if fz is not None and fz[0] > 1.5:
            fz = None

    steps = max(1, int(round(horizon_s / dt_s)))
    z_t0 = z_samples[0][0] if z_samples else t0
    for step in range(1, steps + 1):
        t = t_last + step * dt_s
        u = t - t0
        px = fx[0] * u + fx[1]
        py = fy[0] * u + fy[1]
        pz: float | None = None
        if fz is not None:
            uz = t - z_t0
            pz = fz[0] * uz * uz + fz[1] * uz + fz[2]
        for zone in zones:
            # Skip huge zero-point reference zones like Alliance Zone
            if zone.points <= 0:
                continue
            if point_in_scoring_zone(px, py, zone, z_m=pz, margin_m=margin_m):
                return (zone, t, px, py, pz)
    return None
