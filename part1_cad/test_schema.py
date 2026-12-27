"""Lightweight CPU-only tests for contracts/game_piece.json and pure-Python helpers.

Run locally with zero GPU or heavy dependencies:
    python -m unittest part1_cad/test_schema.py -v
"""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from part1_cad.extract_game_piece import (
    build_hsv_range_from_rgb,
    default_text_prompts,
    infer_shape,
    parse_color_hex,
    rgb_to_opencv_hsv,
)
from part1_cad.render_synthetic_blender import yolo_bbox_from_normalized_points
from part1_cad.schema_validator import load_and_validate, validate_game_piece

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CONFIG = REPO_ROOT / "contracts" / "game_piece.json"
SCHEMA_FILE = REPO_ROOT / "contracts" / "game_piece.schema.json"


class TestGamePieceContract(unittest.TestCase):
    def setUp(self) -> None:
        self.example = json.loads(EXAMPLE_CONFIG.read_text(encoding="utf-8"))

    def test_schema_file_is_valid_json(self) -> None:
        schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
        self.assertEqual(schema.get("type"), "object")
        for key in (
            "name",
            "shape",
            "dimensions_m",
            "text_prompts",
            "hsv_range",
            "reference_renders",
            "scoring_zones",
        ):
            self.assertIn(key, schema["required"])

    def test_example_rebuilt_fuel_is_valid(self) -> None:
        errors = load_and_validate(EXAMPLE_CONFIG)
        self.assertEqual(errors, [], f"Unexpected validation errors: {errors}")
        self.assertEqual(self.example["name"], "fuel")
        self.assertEqual(self.example["shape"], "sphere")
        # 5.91 in ~= 0.1501 m
        for dim in self.example["dimensions_m"]:
            self.assertAlmostEqual(dim, 0.1501, places=3)

    def test_missing_required_key_rejected(self) -> None:
        bad = copy.deepcopy(self.example)
        del bad["hsv_range"]
        errors = validate_game_piece(bad)
        self.assertTrue(any("hsv_range" in e for e in errors))

    def test_negative_dimension_rejected(self) -> None:
        bad = copy.deepcopy(self.example)
        bad["dimensions_m"] = [0.15, -0.15, 0.15]
        errors = validate_game_piece(bad)
        self.assertTrue(any("dimensions_m[1]" in e for e in errors))

    def test_prompt_count_enforced(self) -> None:
        bad = copy.deepcopy(self.example)
        bad["text_prompts"] = ["only one"]
        self.assertTrue(any("text_prompts" in e for e in validate_game_piece(bad)))

        bad["text_prompts"] = ["one", "two", "three", "four"]
        self.assertTrue(any("text_prompts" in e for e in validate_game_piece(bad)))

    def test_hsv_bounds_enforced(self) -> None:
        bad = copy.deepcopy(self.example)
        bad["hsv_range"] = {"low": [180, 50, 50], "high": [190, 255, 255]}
        errors = validate_game_piece(bad)
        self.assertTrue(any("(H)" in e for e in errors))

        # S low > high should fail
        bad2 = copy.deepcopy(self.example)
        bad2["hsv_range"] = {"low": [20, 200, 100], "high": [38, 120, 255]}
        errors2 = validate_game_piece(bad2)
        self.assertTrue(any("low[1]" in e for e in errors2))

        # Red hue wrap-around (low H > high H) should be allowed
        wrap = copy.deepcopy(self.example)
        wrap["hsv_range"] = {"low": [170, 120, 120], "high": [10, 255, 255]}
        self.assertEqual(validate_game_piece(wrap), [])

    def test_scoring_zone_validation(self) -> None:
        bad = copy.deepcopy(self.example)
        bad["scoring_zones"] = [
            {"name": "bad_cyl", "type": "cylinder", "center_m": [1, 2, 3], "radius_m": -0.5, "height_m": 0.2}
        ]
        errors = validate_game_piece(bad)
        self.assertTrue(any("radius_m" in e for e in errors))

        bad["scoring_zones"] = [
            {"name": "bad_box", "type": "box", "center_m": [1, 2, 3]}
        ]
        errors = validate_game_piece(bad)
        self.assertTrue(any("size_m" in e for e in errors))


class TestPurePythonHelpers(unittest.TestCase):
    def test_yellow_color_to_opencv_hsv(self) -> None:
        rgb = parse_color_hex("#F2C900")
        h, s, v = rgb_to_opencv_hsv(rgb)
        self.assertTrue(20 <= h <= 35, f"Expected yellow hue, got {h}")
        self.assertGreater(s, 200)
        self.assertGreater(v, 200)

        hsv_range = build_hsv_range_from_rgb(rgb)
        prompts = default_text_prompts("fuel", "sphere", hsv_range["low"], hsv_range["high"])
        self.assertEqual(len(prompts), 3)
        self.assertTrue(any("yellow" in p for p in prompts))

    def test_infer_shape_primitives(self) -> None:
        self.assertEqual(infer_shape([0.15, 0.15, 0.15], fill_ratio=0.5236), "sphere")
        self.assertEqual(infer_shape([0.15, 0.15, 0.15], fill_ratio=0.98), "cube")
        self.assertEqual(infer_shape([0.15, 0.15, 0.30], fill_ratio=0.785), "cylinder")

    def test_yolo_bbox_projection(self) -> None:
        # Box covering x=[0.2, 0.6], y_blender=[0.3, 0.7] -> y_yolo_center = 1 - 0.5 = 0.5
        bbox = yolo_bbox_from_normalized_points([0.2, 0.6], [0.3, 0.7], 640, 640)
        self.assertIsNotNone(bbox)
        xc, yc, bw, bh = bbox
        self.assertAlmostEqual(xc, 0.4, places=5)
        self.assertAlmostEqual(yc, 0.5, places=5)
        self.assertAlmostEqual(bw, 0.4, places=5)
        self.assertAlmostEqual(bh, 0.4, places=5)

        # Tiny box below pixel threshold is filtered out
        tiny = yolo_bbox_from_normalized_points([0.5, 0.505], [0.5, 0.505], 640, 640, min_bbox_px=10)
        self.assertIsNone(tiny)


if __name__ == "__main__":
    unittest.main()
