"""Pure-Python field homography projection and expected pixel-size estimation.

Maps image pixels ``(u, v)`` on the carpet plane (z = 0) to FRC field meters
``(x_m, y_m)`` and back, without requiring ``numpy`` or ``cv2`` locally.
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
    det = (
        a * (e * i - f * h)
        - b * (d * i - f * g)
        + c * (d * h - e * g)
    )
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


@dataclass(frozen=True)
class FieldHomography:
    """Planar 3x3 homography mapping pixel ``(u, v)`` -> field ``(x_m, y_m)``."""

    pixel_to_field: Matrix3x3
    field_to_pixel: Matrix3x3

    @classmethod
    def from_matrix(cls, matrix: Sequence[Sequence[float]]) -> "FieldHomography":
        h = _normalize_mat3(matrix)
        return cls(pixel_to_field=h, field_to_pixel=_mat3_inv(h))

    @classmethod
    def from_scale(
        cls,
        meters_per_pixel_x: float,
        meters_per_pixel_y: float | None = None,
        origin_field_m: tuple[float, float] = (0.0, 0.0),
    ) -> "FieldHomography":
        """Simple orthographic/flat-plane homography helper (useful for tests/mocking)."""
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
        """Load a 3x3 homography matrix from JSON.

        Accepts either a bare 3x3 list or an object with key ``"H"`` or
        ``"pixel_to_field"``.
        """
        p = Path(path)
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            mat = data.get("pixel_to_field") or data.get("H")
            if mat is None:
                raise ValueError(f"Homography JSON {p} must contain 'pixel_to_field' or 'H'.")
        else:
            mat = data
        return cls.from_matrix(mat)

    def to_field(self, u_px: float, v_px: float) -> tuple[float, float]:
        """Project pixel coordinate ``(u, v)`` onto field meters ``(x_m, y_m)``."""
        x, y, w = _mat3_mul_vec(self.pixel_to_field, (float(u_px), float(v_px), 1.0))
        if abs(w) < 1e-12:
            raise ValueError(f"Pixel ({u_px}, {v_px}) projects to infinity.")
        return (x / w, y / w)

    def to_pixel(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Project field coordinate ``(x_m, y_m)`` back to image pixels ``(u, v)``."""
        u, v, w = _mat3_mul_vec(self.field_to_pixel, (float(x_m), float(y_m), 1.0))
        if abs(w) < 1e-12:
            raise ValueError(f"Field point ({x_m}, {y_m}) projects to infinity.")
        return (u / w, v / w)

    def expected_pixel_size(
        self,
        u_px: float,
        v_px: float,
        dimensions_m: Sequence[float],
    ) -> tuple[float, float]:
        """Estimate expected ``(width_px, height_px)`` of an object centered at ``(u, v)``.

        Projects small X and Y metric offsets around the ground point back into
        image space to account for perspective foreshortening across the field.
        """
        x_m, y_m = self.to_field(u_px, v_px)
        dx_m = float(dimensions_m[0])
        dy_m = float(dimensions_m[1])
        half_span = 0.5 * max(dx_m, dy_m)

        u1, v1 = self.to_pixel(x_m - half_span, y_m)
        u2, v2 = self.to_pixel(x_m + half_span, y_m)
        span_x_px = math.hypot(u2 - u1, v2 - v1)

        u3, v3 = self.to_pixel(x_m, y_m - half_span)
        u4, v4 = self.to_pixel(x_m, y_m + half_span)
        span_y_px = math.hypot(u4 - u3, v4 - v3)

        # Conservative isotropic size estimate for arbitrary orientation.
        min_dim_ratio = min(dimensions_m) / max(dimensions_m)
        width_px = max(span_x_px, span_y_px)
        height_px = max(min(span_x_px, span_y_px), width_px * min_dim_ratio * 0.65)
        return (width_px, height_px)

    def expected_pixel_size_range(
        self,
        u_px: float,
        v_px: float,
        dimensions_m: Sequence[float],
        min_scale: float = 0.45,
        max_scale: float = 2.1,
    ) -> tuple[float, float]:
        """Return ``(min_expected_px, max_expected_px)`` for bbox side filtering."""
        w_px, h_px = self.expected_pixel_size(u_px, v_px, dimensions_m)
        nominal = max(w_px, h_px)
        return (max(2.0, nominal * min_scale), max(4.0, nominal * max_scale))
