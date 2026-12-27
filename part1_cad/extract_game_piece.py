"""Extract geometry, HSV color range, and reference PNG renders from a kickoff 3D model.

Uses `trimesh` (+ `numpy` / `Pillow`). Designed to run locally on CPU.
Supports `.stl`, `.obj`, and `.glb` meshes.

Example:
    python part1_cad/extract_game_piece.py models/am-5801_fuel.stl \
        --name fuel \
        --units in \
        --color-hex "#F2C900" \
        --output contracts/game_piece.json
"""

from __future__ import annotations

import argparse
import colorsys
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

from part1_cad.schema_validator import VALID_SHAPES, validate_game_piece

UNIT_SCALE_TO_METERS = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "in": 0.0254,
}


# ---------------------------------------------------------------------------
# Pure-stdlib color & geometry helpers (unit-testable without trimesh/numpy)
# ---------------------------------------------------------------------------


def parse_color_hex(hex_str: str) -> tuple[int, int, int]:
    """Parse '#RRGGBB' or 'RRGGBB' into (R, G, B) integers in [0, 255]."""
    cleaned = hex_str.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Expected 6-digit hex color, got {hex_str!r}")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def parse_int_triplet(raw: str, name: str) -> tuple[int, int, int]:
    """Parse comma-separated triplet 'a,b,c' into 3 ints."""
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"{name}: expected 3 comma-separated integers, got {raw!r}")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def rgb_to_opencv_hsv(rgb: Sequence[int | float]) -> tuple[int, int, int]:
    """Convert RGB [0..255] to OpenCV HSV (H: 0..179, S: 0..255, V: 0..255)."""
    r, g, b = (max(0.0, min(255.0, float(c))) / 255.0 for c in rgb[:3])
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return (int(round(h * 179.0)), int(round(s * 255.0)), int(round(v * 255.0)))


def build_hsv_range_from_rgb(
    rgb: Sequence[int | float],
    h_tol: int = 12,
    s_tol: int = 75,
    v_tol: int = 75,
) -> dict[str, list[int]]:
    """Build an OpenCV HSV {low, high} range centered on an RGB color."""
    h, s, v = rgb_to_opencv_hsv(rgb)
    h_low = (h - h_tol) % 180 if (h - h_tol) < 0 else h - h_tol
    h_high = (h + h_tol) % 180 if (h + h_tol) > 179 else h + h_tol
    s_low = max(0, s - s_tol)
    s_high = min(255, s + s_tol)
    v_low = max(0, v - v_tol)
    v_high = min(255, v + v_tol)
    return {"low": [h_low, s_low, v_low], "high": [h_high, s_high, v_high]}


def hsv_to_color_name(hsv: Sequence[int]) -> str:
    """Map an OpenCV HSV triplet to a simple concrete color word for prompts."""
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if v < 45:
        return "black"
    if s < 40:
        return "white" if v > 195 else "gray"
    if h < 10 or h >= 170:
        return "red"
    if h < 22:
        return "orange"
    if h < 38:
        return "yellow"
    if h < 85:
        return "green"
    if h < 130:
        return "blue"
    if h < 155:
        return "purple"
    return "pink"


def default_text_prompts(name: str, shape: str, hsv_low: Sequence[int], hsv_high: Sequence[int]) -> list[str]:
    """Generate 3 short, concrete open-vocabulary detection prompts."""
    if hsv_low[0] <= hsv_high[0]:
        h_mid = (hsv_low[0] + hsv_high[0]) // 2
    else:
        h_mid = ((hsv_low[0] + hsv_high[0] + 180) // 2) % 180
    s_mid = (hsv_low[1] + hsv_high[1]) // 2
    v_mid = (hsv_low[2] + hsv_high[2]) // 2
    color_word = hsv_to_color_name((h_mid, s_mid, v_mid))
    shape_word = "ball" if shape == "sphere" else ("ring" if shape == "torus" else shape)
    return [
        f"{color_word} {shape_word}",
        f"{color_word} FRC {name} {shape_word}"[:64].strip(),
        f"bright {color_word} {shape}",
    ]


def infer_shape(
    extents_m: Sequence[float],
    fill_ratio: float | None = None,
    euler_number: int | None = None,
) -> str:
    """Heuristic primitive shape classifier from AABB extents and volume fill ratio."""
    dims = sorted(float(d) for d in extents_m)
    if dims[0] <= 0:
        return "custom"
    aspect_max = dims[2] / dims[0]

    # Torus typically has genus 1 -> Euler characteristic 0
    if euler_number is not None and euler_number == 0 and dims[1] / dims[0] > 1.8:
        return "torus"

    if aspect_max < 1.15:
        if fill_ratio is not None:
            if fill_ratio > 0.85:
                return "cube"
            if 0.42 <= fill_ratio <= 0.66:
                return "sphere"
            if 0.66 < fill_ratio <= 0.85:
                return "cylinder"
        return "sphere"

    if dims[2] / dims[1] < 1.15 or dims[1] / dims[0] < 1.15:
        if fill_ratio is not None and 0.66 <= fill_ratio <= 0.88:
            return "cylinder"
        if fill_ratio is not None and fill_ratio < 0.42:
            return "cone"
        if fill_ratio is not None and fill_ratio > 0.88:
            return "box"
        return "cylinder"

    if fill_ratio is not None and fill_ratio > 0.85:
        return "box"
    return "custom"


# ---------------------------------------------------------------------------
# Mesh loading, color extraction, and thumbnail rendering (trimesh + numpy)
# ---------------------------------------------------------------------------


def _require_deps():
    try:
        import numpy as np  # noqa: F401
        import trimesh  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Missing lightweight local dependencies. Install them with:\n"
            "  pip install -r part1_cad/requirements.txt"
        ) from exc


def load_mesh_in_meters(model_path: Path, units: str):
    """Load an STL/OBJ/GLB into a single trimesh.Trimesh scaled to meters."""
    import trimesh

    loaded = trimesh.load(str(model_path), force=None)
    if isinstance(loaded, trimesh.Scene):
        geometries = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geometries:
            raise ValueError(f"No triangle meshes found in scene: {model_path}")
        mesh = trimesh.util.concatenate(geometries)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise TypeError(f"Unsupported geometry type {type(loaded).__name__} from {model_path}")

    scale = UNIT_SCALE_TO_METERS[units]
    if scale != 1.0:
        mesh.apply_scale(scale)
    # Center the mesh at the origin for consistent thumbnails.
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    return mesh


def extract_dominant_rgb(mesh) -> tuple[tuple[int, int, int] | None, str]:
    """Attempt to extract a representative RGB color from trimesh visuals."""
    import numpy as np

    visual = getattr(mesh, "visual", None)
    if visual is None:
        return None, "none"

    kind = getattr(visual, "kind", None)

    if kind == "texture":
        mat = getattr(visual, "material", None)
        image = getattr(mat, "image", None) if mat is not None else None
        if image is not None:
            arr = np.asarray(image.convert("RGB"), dtype=np.uint8).reshape(-1, 3)
            if arr.size > 0:
                # Filter out near-transparent/pure-white background padding if possible
                med = np.median(arr, axis=0)
                return (int(med[0]), int(med[1]), int(med[2])), "texture_median"
        for attr in ("baseColorFactor", "diffuse"):
            val = getattr(mat, attr, None) if mat is not None else None
            if val is not None and len(val) >= 3:
                arr = np.asarray(val[:3], dtype=float)
                if arr.max() <= 1.0:
                    arr = arr * 255.0
                return (int(round(arr[0])), int(round(arr[1])), int(round(arr[2]))), f"material_{attr}"

    if kind in ("face", "vertex"):
        colors = getattr(visual, "face_colors" if kind == "face" else "vertex_colors", None)
        if colors is not None and len(colors) > 0:
            arr = np.asarray(colors, dtype=np.uint8)[:, :3]
            med = np.median(arr, axis=0)
            # Ignore trimesh's default flat gray [102, 102, 102] when it looks uncolored
            if np.all(med == 102) and np.all(arr == arr[0]):
                return None, "default_gray_ignored"
            return (int(med[0]), int(med[1]), int(med[2])), f"{kind}_colors_median"

    return None, "none"


def _software_render_view(
    mesh,
    view_dir: tuple[float, float, float],
    up_hint: tuple[float, float, float],
    rgb_color: tuple[int, int, int],
    out_path: Path,
    size: int = 512,
) -> None:
    """Headless orthographic z-buffer thumbnail renderer using only numpy + Pillow."""
    import numpy as np
    from PIL import Image

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)

    fwd = np.asarray(view_dir, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(up_hint, dtype=np.float64)
    right = np.cross(up, fwd)
    if np.linalg.norm(right) < 1e-6:
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(up, fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    up /= np.linalg.norm(up)

    # Project vertices into camera basis
    px = verts @ right
    py = verts @ up
    pz = verts @ fwd  # larger is closer to viewer

    span = max(px.max() - px.min(), py.max() - py.min(), 1e-6)
    cx = 0.5 * (px.min() + px.max())
    cy = 0.5 * (py.min() + py.max())
    margin = 0.80  # leave 20% clean border around object
    scale = (size * margin) / span

    sx = (px - cx) * scale + size * 0.5
    sy = -(py - cy) * scale + size * 0.5  # flip Y for image coords

    # Simple key light slightly offset from camera direction
    light_dir = fwd * 0.7 + right * 0.4 + up * 0.5
    light_dir /= np.linalg.norm(light_dir)

    img = np.full((size, size, 3), 245, dtype=np.uint8)
    zbuf = np.full((size, size), -np.inf, dtype=np.float64)
    base_rgb = np.asarray(rgb_color, dtype=np.float64)

    # Back-face culling + flat Lambertian shading
    dots_view = normals @ fwd
    visible = np.where(dots_view > -0.15)[0]
    for fi in visible:
        i0, i1, i2 = faces[fi]
        x0, x1, x2 = sx[i0], sx[i1], sx[i2]
        y0, y1, y2 = sy[i0], sy[i1], sy[i2]
        z0, z1, z2 = pz[i0], pz[i1], pz[i2]

        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(size - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(size - 1, int(math.ceil(max(y0, y1, y2))))
        if max_x < min_x or max_y < min_y:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-9:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :]
        ys = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None]

        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
        w2 = 1.0 - w0 - w1

        mask = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
        if not np.any(mask):
            continue

        z_interp = w0 * z0 + w1 * z1 + w2 * z2
        sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        update = mask & (z_interp > sub_z)
        if not np.any(update):
            continue

        sub_z[update] = z_interp[update]
        ndotl = max(0.0, float(np.dot(normals[fi], light_dir)))
        intensity = 0.28 + 0.72 * ndotl
        shade = np.clip(base_rgb * intensity, 0, 255).astype(np.uint8)
        sub_img = img[min_y : max_y + 1, min_x : max_x + 1]
        sub_img[update] = shade

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="RGB").save(str(out_path))


def render_reference_views(
    mesh,
    out_dir: Path,
    rgb_color: tuple[int, int, int],
    size: int = 512,
    use_trimesh_gl: bool = False,
) -> list[Path]:
    """Render front, side, and isometric PNG thumbnails."""
    out_dir.mkdir(parents=True, exist_ok=True)
    views = [
        ("front.png", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
        ("side.png", (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ("iso.png", (1.0, -1.0, 0.8), (0.0, 0.0, 1.0)),
    ]
    paths: list[Path] = []
    for filename, view_dir, up_hint in views:
        out_path = out_dir / filename
        rendered = False
        if use_trimesh_gl:
            try:
                import numpy as np
                import trimesh

                scene_mesh = mesh.copy()
                scene_mesh.visual.face_colors = [rgb_color[0], rgb_color[1], rgb_color[2], 255]
                scene = trimesh.Scene(scene_mesh)
                fwd = np.asarray(view_dir, dtype=np.float64)
                fwd /= np.linalg.norm(fwd)
                dist = float(np.linalg.norm(mesh.extents)) * 2.2
                pos = fwd * dist
                transform = trimesh.geometry.align_vectors([0, 0, 1], fwd)
                transform[:3, 3] = pos
                scene.camera_transform = transform
                png_bytes = scene.save_image(resolution=(size, size), visible=False)
                if png_bytes:
                    out_path.write_bytes(png_bytes)
                    rendered = True
            except Exception as exc:
                print(f"[warn] trimesh OpenGL render failed ({exc}); using CPU fallback.")
        if not rendered:
            _software_render_view(mesh, view_dir, up_hint, rgb_color, out_path, size=size)
        paths.append(out_path)
    return paths


def _relpath_posix(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract game_piece.json + clean front/side/iso PNGs from a 3D CAD mesh."
    )
    parser.add_argument("model", type=Path, help="Path to .stl, .obj, or .glb game piece model.")
    parser.add_argument("--name", required=True, help="Short lowercase game piece name (e.g. 'fuel').")
    parser.add_argument("--output", type=Path, default=Path("contracts/game_piece.json"))
    parser.add_argument("--renders-dir", type=Path, default=None, help="Output directory for PNG renders.")
    parser.add_argument("--units", choices=sorted(UNIT_SCALE_TO_METERS), default="m")
    parser.add_argument("--shape", choices=sorted(VALID_SHAPES), default=None, help="Override shape heuristic.")
    parser.add_argument("--game-year", type=int, default=2026)
    parser.add_argument("--game-name", type=str, default="REBUILT")
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="2-3 short concrete open-vocabulary prompts (quoted).",
    )
    # Color overrides (essential for colorless .stl files)
    parser.add_argument("--color-hex", type=str, default=None, help="Fallback RGB color as '#RRGGBB'.")
    parser.add_argument("--color-rgb", type=str, default=None, help="Fallback RGB color as 'R,G,B'.")
    parser.add_argument("--hsv-low", type=str, default=None, help="Explicit OpenCV HSV low as 'H,S,V'.")
    parser.add_argument("--hsv-high", type=str, default=None, help="Explicit OpenCV HSV high as 'H,S,V'.")
    parser.add_argument("--h-tol", type=int, default=12)
    parser.add_argument("--s-tol", type=int, default=75)
    parser.add_argument("--v-tol", type=int, default=75)
    # Scoring zones
    parser.add_argument(
        "--scoring-zones-json",
        type=Path,
        default=None,
        help="Optional JSON file containing an array of scoring_zones.",
    )
    parser.add_argument(
        "--preserve-zones",
        action="store_true",
        help="Preserve existing scoring_zones from --output if it already exists.",
    )
    parser.add_argument("--thumb-size", type=int, default=512)
    parser.add_argument(
        "--use-trimesh-gl",
        action="store_true",
        help="Attempt trimesh OpenGL rendering before falling back to CPU z-buffer renderer.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    _require_deps()

    if not args.model.exists():
        print(f"ERROR: model file not found: {args.model}", file=sys.stderr)
        return 1

    mesh = load_mesh_in_meters(args.model, args.units)
    extents_m = [round(float(v), 5) for v in mesh.extents]
    if max(extents_m) > 2.0:
        print(
            f"[warn] Largest dimension is {max(extents_m):.3f} m. "
            "Did you forget --units mm or --units in?",
            file=sys.stderr,
        )

    watertight = bool(mesh.is_watertight)
    volume_m3 = float(mesh.volume) if watertight else None
    bbox_vol = float(extents_m[0] * extents_m[1] * extents_m[2])
    fill_ratio = (volume_m3 / bbox_vol) if (volume_m3 is not None and bbox_vol > 0) else None
    euler = int(mesh.euler_number) if watertight else None
    shape = args.shape or infer_shape(extents_m, fill_ratio=fill_ratio, euler_number=euler)

    # Resolve HSV bounds & thumbnail RGB color
    color_source = "none"
    render_rgb: tuple[int, int, int] = (200, 200, 200)
    hsv_range: dict[str, list[int]]

    if (args.hsv_low is None) ^ (args.hsv_high is None):
        print("ERROR: pass both --hsv-low and --hsv-high together.", file=sys.stderr)
        return 1

    if args.hsv_low and args.hsv_high:
        low = list(parse_int_triplet(args.hsv_low, "--hsv-low"))
        high = list(parse_int_triplet(args.hsv_high, "--hsv-high"))
        hsv_range = {"low": low, "high": high}
        color_source = "cli_hsv"
        if args.color_hex:
            render_rgb = parse_color_hex(args.color_hex)
        elif args.color_rgb:
            render_rgb = parse_int_triplet(args.color_rgb, "--color-rgb")
        else:
            h_mid = ((low[0] + high[0]) * 0.5) / 179.0
            s_mid = ((low[1] + high[1]) * 0.5) / 255.0
            v_mid = ((low[2] + high[2]) * 0.5) / 255.0
            r, g, b = colorsys.hsv_to_rgb(h_mid, s_mid, v_mid)
            render_rgb = (int(r * 255), int(g * 255), int(b * 255))
    elif args.color_hex:
        render_rgb = parse_color_hex(args.color_hex)
        hsv_range = build_hsv_range_from_rgb(render_rgb, args.h_tol, args.s_tol, args.v_tol)
        color_source = "cli_color_hex"
    elif args.color_rgb:
        render_rgb = parse_int_triplet(args.color_rgb, "--color-rgb")
        hsv_range = build_hsv_range_from_rgb(render_rgb, args.h_tol, args.s_tol, args.v_tol)
        color_source = "cli_color_rgb"
    else:
        dom_rgb, color_source = extract_dominant_rgb(mesh)
        if dom_rgb is None:
            print(
                "ERROR: mesh has no usable color/material (common for .stl).\n"
                "Re-run with --color-hex '#RRGGBB', --color-rgb 'R,G,B', or --hsv-low/--hsv-high.",
                file=sys.stderr,
            )
            return 1
        render_rgb = dom_rgb
        hsv_range = build_hsv_range_from_rgb(render_rgb, args.h_tol, args.s_tol, args.v_tol)

    prompts = args.prompts or default_text_prompts(args.name, shape, hsv_range["low"], hsv_range["high"])

    renders_dir = args.renders_dir or Path("part1_cad/renders") / args.name
    render_paths = render_reference_views(
        mesh,
        renders_dir,
        render_rgb,
        size=args.thumb_size,
        use_trimesh_gl=args.use_trimesh_gl,
    )

    scoring_zones: list[dict[str, Any]] = []
    if args.scoring_zones_json:
        scoring_zones = json.loads(args.scoring_zones_json.read_text(encoding="utf-8"))
    elif args.preserve_zones and args.output.exists():
        existing = json.loads(args.output.read_text(encoding="utf-8"))
        scoring_zones = existing.get("scoring_zones", [])

    cwd = Path.cwd()
    config: dict[str, Any] = {
        "schema_version": "1.0.0",
        "game_year": args.game_year,
        "game_name": args.game_name,
        "name": args.name,
        "shape": shape,
        "dimensions_m": extents_m,
        "text_prompts": prompts,
        "hsv_range": hsv_range,
        "reference_renders": [_relpath_posix(p, cwd) for p in render_paths],
        "scoring_zones": scoring_zones,
        "source_model": {
            "path": _relpath_posix(args.model, cwd),
            "units": args.units,
            "color_source": color_source,
            "watertight": watertight,
            "vertex_count": int(len(mesh.vertices)),
            "face_count": int(len(mesh.faces)),
            "volume_m3": round(volume_m3, 6) if volume_m3 is not None else None,
        },
    }

    errors = validate_game_piece(config)
    if errors:
        print("ERROR: generated config failed schema validation:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} ({shape}, {extents_m} m, {len(render_paths)} renders in {renders_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
