"""Pure-Python field homography fitting and ground-plane projection.

Supports fitting a planar 3x3 homography ``H`` from 4 to 6+ clicked/configured
field corner correspondences ``(u_px, v_px) <-> (x_m, y_m)`` using normalized
Direct Linear Transform (DLT) solved with Gaussian elimination — zero ``numpy``
or ``cv2`` dependency required.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

Matrix3x3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]

Point2D = tuple[float, float]


def _mat3_mul(a: Matrix3x3, b: Matrix3x3) -> Matrix3x3:
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )  # type: ignore[return-value]


def _mat3_mul_vec(m: Matrix3x3, v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mat3_inv(m: Matrix3x3) -> Matrix3x3:
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        raise ValueError("Homography matrix is singular and cannot be inverted.")
    inv_det = 1.0 / det
    return (
        ((e * i - f * h) * inv_det, (c * h - b * i) * inv_det, (b * f - c * e) * inv_det),
        ((f * g - d * i) * inv_det, (a * i - c * g) * inv_det, (c * d - a * f) * inv_det),
        ((d * h - e * g) * inv_det, (b * g - a * h) * inv_det, (a * e - b * d) * inv_det),
    )


def _normalize_mat3(rows: Sequence[Sequence[float]]) -> Matrix3x3:
    if len(rows) != 3 or any(len(r) != 3 for r in rows):
        raise ValueError("Homography matrix must be 3x3.")
    return (
        (float(rows[0][0]), float(rows[0][1]), float(rows[0][2])),
        (float(rows[1][0]), float(rows[1][1]), float(rows[1][2])),
        (float(rows[2][0]), float(rows[2][1]), float(rows[2][2])),
    )


def _hartley_normalize(points: Sequence[Point2D]) -> tuple[list[Point2D], Matrix3x3]:
    """Translate centroid to origin and scale mean distance to sqrt(2)."""
    n = len(points)
    cx = sum(p[0] for p in points) / n
    cy = sum(p[1] for p in points) / n
    mean_dist = sum(math.hypot(p[0] - cx, p[1] - cy) for p in points) / n
    if mean_dist < 1e-12:
        raise ValueError("Degenerate points: all correspondences collapse to one location.")
    scale = math.sqrt(2.0) / mean_dist
    normed = [((p[0] - cx) * scale, (p[1] - cy) * scale) for p in points]
    t = (
        (scale, 0.0, -scale * cx),
        (0.0, scale, -scale * cy),
        (0.0, 0.0, 1.0),
    )
    return normed, t


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve square linear system ``a @ x = b`` via Gaussian elimination with partial pivoting."""
    n = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Linear system is singular (check for collinear corner points).")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]

        div = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= div

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def _solve_least_squares(rows: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve overdetermined ``A @ x ≈ b`` via normal equations ``(A^T A) x = A^T b``."""
    m = len(rows)
    n = len(rows[0])
    ata = [[0.0] * n for _ in range(n)]
    atb = [0.0] * n
    for i in range(m):
        ri = rows[i]
        bi = rhs[i]
        for j in range(n):
            rij = ri[j]
            atb[j] += rij * bi
            for k in range(n):
                ata[j][k] += rij * ri[k]
    return _solve_linear_system(ata, atb)


def fit_homography_dlt(
    pixel_points: Sequence[Point2D],
    field_points: Sequence[Point2D],
) -> Matrix3x3:
    """Fit 3x3 homography ``H`` mapping ``pixel_points -> field_points``.

    Uses Hartley-normalized DLT with ``h33 = 1`` solved via normal equations
    (exact for 4 non-collinear points, least-squares for 5-6+ points).
    """
    if len(pixel_points) != len(field_points):
        raise ValueError(
            f"Point count mismatch: {len(pixel_points)} pixel vs {len(field_points)} field."
        )
    if len(pixel_points) < 4:
        raise ValueError(f"At least 4 corner correspondences are required, got {len(pixel_points)}.")

    src_n, t_src = _hartley_normalize([(float(u), float(v)) for u, v in pixel_points])
    dst_n, t_dst = _hartley_normalize([(float(x), float(y)) for x, y in field_points])

    rows: list[list[float]] = []
    rhs: list[float] = []
    for (u, v), (x, y) in zip(src_n, dst_n):
        rows.append([u, v, 1.0, 0.0, 0.0, 0.0, -x * u, -x * v])
        rhs.append(x)
        rows.append([0.0, 0.0, 0.0, u, v, 1.0, -y * u, -y * v])
        rhs.append(y)

    h_vec = _solve_least_squares(rows, rhs)
    h_norm: Matrix3x3 = (
        (h_vec[0], h_vec[1], h_vec[2]),
        (h_vec[3], h_vec[4], h_vec[5]),
        (h_vec[6], h_vec[7], 1.0),
    )

    h = _mat3_mul(_mat3_inv(t_dst), _mat3_mul(h_norm, t_src))
    if abs(h[2][2]) > 1e-12:
        s = 1.0 / h[2][2]
        h = tuple(tuple(v * s for v in row) for row in h)  # type: ignore[assignment]
    return h


def bbox_bottom_center(bbox_xyxy: Sequence[float]) -> Point2D:
    """Return the bottom-center pixel ``((x1 + x2) / 2, y2)`` of a robot bounding box."""
    x1, _, x2, y2 = (float(v) for v in bbox_xyxy)
    return ((x1 + x2) * 0.5, y2)


def default_frc_field_corners_m(
    field_length_m: float = 16.54,
    field_width_m: float = 8.21,
) -> list[Point2D]:
    """Standard 4 outer carpet corners in field meters: BL, BR, TR, TL."""
    return [
        (0.0, 0.0),
        (float(field_length_m), 0.0),
        (float(field_length_m), float(field_width_m)),
        (0.0, float(field_width_m)),
    ]


@dataclass(frozen=True)
class FieldHomography:
    """Planar 3x3 homography mapping pixel ``(u, v)`` <-> field meters ``(x_m, y_m)``."""

    pixel_to_field: Matrix3x3
    field_to_pixel: Matrix3x3

    @classmethod
    def from_matrix(cls, matrix: Sequence[Sequence[float]]) -> "FieldHomography":
        h = _normalize_mat3(matrix)
        return cls(pixel_to_field=h, field_to_pixel=_mat3_inv(h))

    @classmethod
    def from_point_pairs(
        cls,
        pixel_points: Sequence[Point2D],
        field_points: Sequence[Point2D],
    ) -> "FieldHomography":
        """Fit homography from 4-6+ pixel-to-field corner correspondences."""
        h = fit_homography_dlt(pixel_points, field_points)
        return cls.from_matrix(h)

    @classmethod
    def from_scale(
        cls,
        meters_per_pixel_x: float,
        meters_per_pixel_y: float | None = None,
        origin_field_m: Point2D = (0.0, 0.0),
    ) -> "FieldHomography":
        """Simple orthographic homography helper (useful for tests/mocking)."""
        sy = meters_per_pixel_x if meters_per_pixel_y is None else meters_per_pixel_y
        ox, oy = origin_field_m
        return cls.from_matrix(
            [
                [meters_per_pixel_x, 0.0, ox],
                [0.0, sy, oy],
                [0.0, 0.0, 1.0],
            ]
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "FieldHomography":
        """Load a homography from JSON.

        Accepts:
        - A bare 3x3 matrix list
        - An object with ``"pixel_to_field"`` or ``"H"``
        - An object with ``"pixel_points"`` and ``"field_points"`` (4-6+ pairs)
        """
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if "pixel_points" in data and "field_points" in data:
                px_pts = [(float(pt[0]), float(pt[1])) for pt in data["pixel_points"]]
                fld_pts = [(float(pt[0]), float(pt[1])) for pt in data["field_points"]]
                return cls.from_point_pairs(px_pts, fld_pts)
            mat = data.get("pixel_to_field") or data.get("H")
            if mat is None:
                raise ValueError(
                    f"Homography JSON {p} must contain 'pixel_points'+'field_points', "
                    "'pixel_to_field', or 'H'."
                )
            return cls.from_matrix(mat)
        return cls.from_matrix(data)

    def to_json(
        self,
        path: str | Path,
        pixel_points: Sequence[Point2D] | None = None,
        field_points: Sequence[Point2D] | None = None,
    ) -> None:
        """Save homography matrix (and optional corner pairs) to JSON."""
        payload: dict[str, object] = {
            "pixel_to_field": [list(row) for row in self.pixel_to_field],
        }
        if pixel_points is not None and field_points is not None:
            payload["pixel_points"] = [list(pt) for pt in pixel_points]
            payload["field_points"] = [list(pt) for pt in field_points]
            mean_err, max_err = self.reprojection_error_m(pixel_points, field_points)
            payload["reprojection_rmse_m"] = round(mean_err, 5)
            payload["reprojection_max_err_m"] = round(max_err, 5)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def to_field(self, u_px: float, v_px: float) -> Point2D:
        """Project pixel ``(u, v)`` onto field meters ``(x_m, y_m)``."""
        x, y, w = _mat3_mul_vec(self.pixel_to_field, (float(u_px), float(v_px), 1.0))
        if abs(w) < 1e-12:
            raise ValueError(f"Pixel ({u_px}, {v_px}) projects to infinity.")
        return (x / w, y / w)

    def to_pixel(self, x_m: float, y_m: float) -> Point2D:
        """Project field coordinate ``(x_m, y_m)`` back to image pixels ``(u, v)``."""
        u, v, w = _mat3_mul_vec(self.field_to_pixel, (float(x_m), float(y_m), 1.0))
        if abs(w) < 1e-12:
            raise ValueError(f"Field point ({x_m}, {y_m}) projects to infinity.")
        return (u / w, v / w)

    def project_bbox_bottom_center(self, bbox_xyxy: Sequence[float]) -> Point2D:
        """Project a robot bounding box's bottom-center pixel to ``(x_m, y_m)``."""
        u, v = bbox_bottom_center(bbox_xyxy)
        return self.to_field(u, v)

    def reprojection_error_m(
        self,
        pixel_points: Sequence[Point2D],
        field_points: Sequence[Point2D],
    ) -> tuple[float, float]:
        """Return ``(rmse_m, max_err_m)`` for a set of corner correspondences."""
        errs = []
        for (u, v), (tx, ty) in zip(pixel_points, field_points):
            px, py = self.to_field(u, v)
            errs.append(math.hypot(px - tx, py - ty))
        rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
        return rmse, max(errs)
