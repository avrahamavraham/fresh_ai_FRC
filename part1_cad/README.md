# Part 1 — Kickoff CAD to Contract & Synthetic Dataset

Converts a kickoff 3D game piece model (`.stl`, `.obj`, or `.glb`) into:
1. A standardized [`contracts/game_piece.json`](../contracts/game_piece.json) config validated against [`contracts/game_piece.schema.json`](../contracts/game_piece.schema.json).
2. Clean front, side, and isometric PNG reference thumbnails.
3. A YOLO-ready dataset of 1,000 randomized synthetic images rendered via headless Blender on **Google Colab or Kaggle T4 GPU**.

> **Local machine note:** Never install `torch`, `ultralytics`, or Blender locally. Run only the lightweight CPU extractor and schema validator locally; run Blender rendering and detector training on Colab/Kaggle.

## Files

- `extract_game_piece.py` — CPU script (`trimesh`, `numpy`, `Pillow`) that extracts bounding-box dimensions in meters, shape heuristic, OpenCV HSV color range, open-vocabulary text prompts, and `front.png` / `side.png` / `iso.png` thumbnails (includes a pure-`numpy`/Pillow z-buffer fallback if OpenGL is unavailable).
- `render_synthetic_blender.py` — Standalone headless Blender (`bpy`) script for Colab/Kaggle T4 GPU that generates randomized synthetic images (varied angles, 3-point lighting, HDRI/photo backgrounds, motion blur, distractors, multi-instance scenes) and auto-generated YOLO labels + `data.yaml`.
- `schema_validator.py` — Zero-dependency stdlib validator for `contracts/game_piece.json`.
- `test_schema.py` — Zero-dependency CPU `unittest` suite validating the 2026 REBUILT `fuel` example, negative cases, color/HSV helpers, shape heuristics, and YOLO bbox projection math.
- `requirements.txt` — Lightweight local CPU dependencies (`numpy`, `trimesh`, `Pillow`).

## 1. Local Setup (CPU only)

```bash
pip install -r part1_cad/requirements.txt
```

## 2. Extract Game Piece Config & Reference Renders

Colorless `.stl` example (2026 FRC REBUILT AndyMark `am-5801` FUEL ball, 5.91 in yellow foam ball):

```bash
python part1_cad/extract_game_piece.py models/am-5801_fuel.stl \
  --name fuel \
  --units in \
  --color-hex "#F2C900" \
  --game-year 2026 \
  --game-name REBUILT \
  --preserve-zones \
  --output contracts/game_piece.json
```

Textured `.glb` or `.obj` example (HSV bounds auto-derived from the mesh's material/texture):

```bash
python part1_cad/extract_game_piece.py models/game_piece.glb \
  --name fuel \
  --units m \
  --output contracts/game_piece.json
```

Explicit OpenCV HSV override (useful when tuning under venue LEDs):

```bash
python part1_cad/extract_game_piece.py models/am-5801_fuel.stl \
  --name fuel \
  --units in \
  --hsv-low 20,120,120 \
  --hsv-high 38,255,255 \
  --output contracts/game_piece.json
```

Then fill in `scoring_zones` in `contracts/game_piece.json` using the official game manual (boxes with `center_m` + `size_m`, or cylinders with `center_m` + `radius_m` + `height_m`, in field meters).

## 3. Validate Schema (CPU only, zero extra packages)

```bash
python part1_cad/schema_validator.py contracts/game_piece.json
python -m unittest part1_cad/test_schema.py -v
```

## 4. Render 1,000 Synthetic Images on Google Colab / Kaggle T4 GPU

In a **GPU (T4)** Colab or Kaggle notebook cell:

```bash
# Install headless Blender (example: Blender 4.2 LTS on Ubuntu x86_64)
wget -q https://download.blender.org/release/Blender4.2/blender-4.2.0-linux-x64.tar.xz
tar -xf blender-4.2.0-linux-x64.tar.xz
mv blender-4.2.0-linux-x64 /usr/local/blender
ln -sf /usr/local/blender/blender /usr/local/bin/blender

# Render 1,000 randomized synthetic images + YOLO bounding-box labels
blender --background --python part1_cad/render_synthetic_blender.py -- \
  --model models/am-5801_fuel.stl \
  --config contracts/game_piece.json \
  --units in \
  --color-hex "#F2C900" \
  --num-images 1000 \
  --img-size 640 \
  --samples 24 \
  --max-instances 4 \
  --num-distractors 3 \
  --output-dir synthetic_dataset
```

Optional flags for stronger sim-to-real transfer:
- `--hdri-dir path/to/hdris` — randomize `.hdr` / `.exr` arena lighting environments.
- `--bg-dir path/to/backgrounds` — composite transparent renders over random `.jpg` / `.png` gym/field photos.
- `--motion-blur-prob 0.45` — probability of keyframed motion blur per instance.

The script outputs a YOLO-ready directory:

```text
synthetic_dataset/
  images/train/*.jpg
  images/val/*.jpg
  labels/train/*.txt
  labels/val/*.txt
  data.yaml
```
