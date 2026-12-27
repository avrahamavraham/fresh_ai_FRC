"""Headless Blender (bpy) synthetic dataset generator for Google Colab / Kaggle T4 GPU.

Do NOT run this locally without Blender/GPU. Upload your kickoff CAD file (and
optionally contracts/game_piece.json) to Colab or Kaggle and run:

    blender --background --python part1_cad/render_synthetic_blender.py -- \
        --model models/am-5801_fuel.stl \
        --config contracts/game_piece.json \
        --color-hex "#F2C900" \
        --units in \
        --num-images 1000 \
        --output-dir synthetic_dataset

Outputs a YOLO-ready dataset:
    synthetic_dataset/
        images/train/000000.jpg
        images/val/...
        labels/train/000000.txt
        labels/val/...
        data.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

UNIT_SCALE_TO_METERS = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "in": 0.0254,
}


def parse_args() -> argparse.Namespace:
    # Blender places script arguments after "--"
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(
        description="Render 1,000 randomized synthetic images + YOLO labels with headless Blender."
    )
    parser.add_argument("--model", type=Path, required=True, help="Path to .stl, .obj, or .glb model.")
    parser.add_argument("--config", type=Path, default=None, help="Optional contracts/game_piece.json.")
    parser.add_argument("--class-name", type=str, default=None, help="YOLO class name (overrides config.name).")
    parser.add_argument("--units", choices=sorted(UNIT_SCALE_TO_METERS), default="m")
    parser.add_argument("--color-hex", type=str, default=None, help="Base PBR color '#RRGGBB' for uncolored meshes.")
    parser.add_argument("--num-images", type=int, default=1000)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--samples", type=int, default=24, help="Cycles samples per image (T4 handles 16-32 fast).")
    parser.add_argument("--max-instances", type=int, default=4, help="Max game piece copies per rendered image.")
    parser.add_argument("--num-distractors", type=int, default=3, help="Random distractor primitives per scene.")
    parser.add_argument("--hdri-dir", type=Path, default=None, help="Optional folder of .hdr/.exr environment maps.")
    parser.add_argument("--bg-dir", type=Path, default=None, help="Optional folder of .jpg/.png background photos.")
    parser.add_argument("--motion-blur-prob", type=float, default=0.45)
    parser.add_argument("--min-bbox-px", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("synthetic_dataset"))
    return parser.parse_args(argv)


def hex_to_linear_rgba(hex_str: str) -> tuple[float, float, float, float]:
    cleaned = hex_str.strip().lstrip("#")
    srgb = [int(cleaned[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]

    def srgb_to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (srgb_to_lin(srgb[0]), srgb_to_lin(srgb[1]), srgb_to_lin(srgb[2]), 1.0)


def yolo_bbox_from_normalized_points(
    xs: list[float],
    ys: list[float],
    img_w: int,
    img_h: int,
    min_bbox_px: float = 10.0,
) -> tuple[float, float, float, float] | None:
    """Compute clipped YOLO (xc, yc, w, h) from Blender world_to_camera_view points.

    Blender image coordinates have y=0 at bottom and y=1 at top; YOLO uses y=0 at top.
    """
    if not xs or not ys:
        return None
    x0 = max(0.0, min(xs))
    x1 = min(1.0, max(xs))
    y0_b = max(0.0, min(ys))
    y1_b = min(1.0, max(ys))
    if x1 <= x0 or y1_b <= y0_b:
        return None
    bw = x1 - x0
    bh = y1_b - y0_b
    if bw * img_w < min_bbox_px or bh * img_h < min_bbox_px:
        return None
    xc = 0.5 * (x0 + x1)
    yc = 1.0 - 0.5 * (y0_b + y1_b)
    return (xc, yc, bw, bh)


def main() -> None:
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Euler, Vector

    args = parse_args()
    rng = random.Random(args.seed)

    class_name = args.class_name
    if class_name is None and args.config and args.config.exists():
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        class_name = cfg.get("name", "game_piece")
    class_name = class_name or "game_piece"

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    # ------------------------------------------------------------------
    # Reset scene & configure Cycles GPU (OPTIX/CUDA on T4, else CPU)
    # ------------------------------------------------------------------
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.render.resolution_x = args.img_size
    scene.render.resolution_y = args.img_size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 92
    scene.frame_start = 0
    scene.frame_end = 1
    scene.frame_set(0)

    prefs = bpy.context.preferences.addons["cycles"].preferences
    gpu_enabled = False
    for device_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = device_type
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == device_type]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == device_type
                scene.cycles.device = "GPU"
                gpu_enabled = True
                print(f"[blender] Using Cycles GPU backend: {device_type} ({len(gpus)} device(s))")
                break
        except Exception:
            continue
    if not gpu_enabled:
        scene.cycles.device = "CPU"
        print("[blender] No OPTIX/CUDA GPU detected; falling back to CPU.")

    # ------------------------------------------------------------------
    # Import game piece mesh (supports Blender 3.6 & 4.x operators)
    # ------------------------------------------------------------------
    ext = args.model.suffix.lower()
    if ext == ".stl":
        if hasattr(bpy.ops.wm, "stl_import"):
            bpy.ops.wm.stl_import(filepath=str(args.model))
        else:
            bpy.ops.import_mesh.stl(filepath=str(args.model))
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(args.model))
        else:
            bpy.ops.import_scene.obj(filepath=str(args.model))
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(args.model))
    else:
        raise ValueError(f"Unsupported model extension: {ext}")

    imported_meshes = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    if not imported_meshes:
        raise RuntimeError(f"No mesh objects imported from {args.model}")

    # Join multi-part meshes into a single template object
    bpy.ops.object.select_all(action="DESELECT")
    for obj in imported_meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = imported_meshes[0]
    if len(imported_meshes) > 1:
        bpy.ops.object.join()
    template_obj = bpy.context.view_layer.objects.active
    template_obj.name = f"{class_name}_template"

    scale = UNIT_SCALE_TO_METERS[args.units]
    template_obj.scale = (scale, scale, scale)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    template_obj.location = (0.0, 0.0, 0.0)

    obj_radius = max(template_obj.dimensions) * 0.5
    if obj_radius <= 0:
        raise RuntimeError("Imported mesh has zero dimensions.")

    # Ensure template has a Principled BSDF material we can jitter
    if not template_obj.data.materials or args.color_hex:
        mat = bpy.data.materials.new(name=f"{class_name}_mat")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        base_rgba = hex_to_linear_rgba(args.color_hex or "#F2C900")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = base_rgba
            bsdf.inputs["Roughness"].default_value = 0.55
        template_obj.data.materials.clear()
        template_obj.data.materials.append(mat)
    else:
        mat = template_obj.data.materials[0]

    # Hide template from renders; we render instanced copies
    template_obj.hide_render = True
    template_obj.hide_viewport = True

    # ------------------------------------------------------------------
    # World / HDRI / Background setup
    # ------------------------------------------------------------------
    world = bpy.data.worlds.new("SyntheticWorld")
    scene.world = world
    world.use_nodes = True
    wnodes = world.node_tree.nodes
    wlinks = world.node_tree.links
    wnodes.clear()

    w_out = wnodes.new("ShaderNodeOutputWorld")
    w_bg = wnodes.new("ShaderNodeBackground")
    wlinks.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

    hdri_files = []
    if args.hdri_dir and args.hdri_dir.exists():
        hdri_files = sorted(
            p for p in args.hdri_dir.iterdir() if p.suffix.lower() in {".hdr", ".exr"}
        )

    bg_files = []
    if args.bg_dir and args.bg_dir.exists():
        bg_files = sorted(
            p for p in args.bg_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

    env_tex_node = None
    if hdri_files:
        env_tex_node = wnodes.new("ShaderNodeTexEnvironment")
        wlinks.new(env_tex_node.outputs["Color"], w_bg.inputs["Color"])
    elif bg_files:
        scene.render.film_transparent = True
        scene.use_nodes = True
        cnodes = scene.node_tree.nodes
        clinks = scene.node_tree.links
        cnodes.clear()
        rl_node = cnodes.new("CompositorNodeRLayers")
        bg_img_node = cnodes.new("CompositorNodeImage")
        scale_node = cnodes.new("CompositorNodeScale")
        scale_node.space = "RENDER_SIZE"
        scale_node.frame_method = "CROP"
        alpha_over = cnodes.new("CompositorNodeAlphaOver")
        comp_out = cnodes.new("CompositorNodeComposite")
        clinks.new(bg_img_node.outputs["Image"], scale_node.inputs["Image"])
        clinks.new(scale_node.outputs["Image"], alpha_over.inputs[1])
        clinks.new(rl_node.outputs["Image"], alpha_over.inputs[2])
        clinks.new(alpha_over.outputs["Image"], comp_out.inputs["Image"])

    # ------------------------------------------------------------------
    # Camera & 3-point randomized rig
    # ------------------------------------------------------------------
    cam_data = bpy.data.cameras.new("Camera")
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    lights = []
    for lname in ("KeyLight", "FillLight", "RimLight"):
        ldata = bpy.data.lights.new(name=lname, type="AREA")
        ldata.size = rng.uniform(0.5, 2.0)
        lobj = bpy.data.objects.new(name=lname, object_data=ldata)
        scene.collection.objects.link(lobj)
        lights.append(lobj)

    # Pre-create output directories
    for split in ("train", "val"):
        (args.output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Write YOLO data.yaml
    data_yaml = (
        f"path: {args.output_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        f"names: ['{class_name}']\n"
    )
    (args.output_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    def point_camera_at(obj, target: Vector) -> None:
        direction = target - obj.location
        rot_quat = direction.to_track_quat("-Z", "Y")
        obj.rotation_euler = rot_quat.to_euler()

    def spawn_distractor(idx: int):
        kind = rng.choice(("cube", "uv_sphere", "cylinder"))
        if kind == "cube":
            bpy.ops.mesh.primitive_cube_add(size=obj_radius * rng.uniform(0.6, 2.2))
        elif kind == "uv_sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(radius=obj_radius * rng.uniform(0.4, 1.3))
        else:
            bpy.ops.mesh.primitive_cylinder_add(
                radius=obj_radius * rng.uniform(0.3, 1.0),
                depth=obj_radius * rng.uniform(0.8, 3.0),
            )
        dobj = bpy.context.active_object
        dobj.name = f"distractor_{idx}"
        # Keep distractors slightly away from the origin cluster
        angle = rng.uniform(0, 2 * math.pi)
        dist = obj_radius * rng.uniform(4.5, 10.0)
        dobj.location = (
            math.cos(angle) * dist,
            math.sin(angle) * dist,
            rng.uniform(-obj_radius * 4.0, obj_radius * 4.0),
        )
        dobj.rotation_euler = (
            rng.uniform(0, math.pi),
            rng.uniform(0, math.pi),
            rng.uniform(0, math.pi),
        )
        dmat = bpy.data.materials.new(name=f"distractor_mat_{idx}")
        dmat.use_nodes = True
        bsdf = dmat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (
                rng.random(),
                rng.random(),
                rng.random(),
                1.0,
            )
            bsdf.inputs["Roughness"].default_value = rng.uniform(0.2, 0.9)
        dobj.data.materials.append(dmat)
        return dobj

    # ------------------------------------------------------------------
    # Render loop
    # ------------------------------------------------------------------
    val_count = int(round(args.num_images * args.val_split))
    indices = list(range(args.num_images))
    val_set = set(rng.sample(indices, val_count))

    for i in indices:
        split = "val" if i in val_set else "train"
        instances = []
        distractors = []

        # Randomize HDRI or background image
        if env_tex_node is not None and hdri_files:
            hdri_path = rng.choice(hdri_files)
            img = bpy.data.images.load(str(hdri_path), check_existing=True)
            env_tex_node.image = img
            w_bg.inputs["Strength"].default_value = rng.uniform(0.5, 2.0)
        else:
            w_bg.inputs["Color"].default_value = (
                rng.uniform(0.05, 0.65),
                rng.uniform(0.05, 0.65),
                rng.uniform(0.05, 0.65),
                1.0,
            )
            w_bg.inputs["Strength"].default_value = rng.uniform(0.4, 1.5)
            if bg_files:
                bg_img_node.image = bpy.data.images.load(str(rng.choice(bg_files)), check_existing=True)

        # Jitter game piece material roughness for domain randomization
        if mat and mat.use_nodes:
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Roughness"].default_value = rng.uniform(0.25, 0.85)

        # Spawn 1..max_instances non-overlapping copies
        n_inst = rng.randint(1, max(1, args.max_instances))
        placed_centers: list[Vector] = []
        for k in range(n_inst):
            inst = template_obj.copy()
            inst.data = template_obj.data
            inst.name = f"{class_name}_{k}"
            inst.hide_render = False
            inst.hide_viewport = False
            scene.collection.objects.link(inst)

            pos = Vector((0.0, 0.0, 0.0))
            for _ in range(20):
                cand = Vector(
                    (
                        rng.uniform(-obj_radius * 3.0, obj_radius * 3.0),
                        rng.uniform(-obj_radius * 3.0, obj_radius * 3.0),
                        rng.uniform(-obj_radius * 1.5, obj_radius * 1.5),
                    )
                )
                if all((cand - p).length > obj_radius * 2.1 for p in placed_centers):
                    pos = cand
                    break
            placed_centers.append(pos)

            rot = Euler(
                (
                    rng.uniform(0, 2 * math.pi),
                    rng.uniform(0, 2 * math.pi),
                    rng.uniform(0, 2 * math.pi),
                ),
                "XYZ",
            )
            inst.location = pos
            inst.rotation_euler = rot

            # Motion blur via keyframed displacement between frame 0 and 1
            if rng.random() < args.motion_blur_prob:
                inst.keyframe_insert(data_path="location", frame=0)
                inst.keyframe_insert(data_path="rotation_euler", frame=0)
                inst.location = pos + Vector(
                    (
                        rng.uniform(-obj_radius * 0.4, obj_radius * 0.4),
                        rng.uniform(-obj_radius * 0.4, obj_radius * 0.4),
                        rng.uniform(-obj_radius * 0.4, obj_radius * 0.4),
                    )
                )
                inst.rotation_euler = Euler(
                    (rot.x + rng.uniform(-0.25, 0.25), rot.y + rng.uniform(-0.25, 0.25), rot.z),
                    "XYZ",
                )
                inst.keyframe_insert(data_path="location", frame=1)
                inst.keyframe_insert(data_path="rotation_euler", frame=1)
                scene.render.use_motion_blur = True
                scene.render.motion_blur_shutter = rng.uniform(0.2, 0.65)
            else:
                scene.render.use_motion_blur = False

            instances.append(inst)

        # Spawn random distractor primitives
        for d_idx in range(args.num_distractors):
            distractors.append(spawn_distractor(d_idx))

        # Randomize camera orbit & framing
        cam_data.lens = rng.uniform(28.0, 55.0)
        dist = obj_radius * rng.uniform(6.0, 24.0)
        az = rng.uniform(0.0, 2.0 * math.pi)
        el = rng.uniform(-0.35, 1.05)
        cam_obj.location = (
            dist * math.cos(el) * math.cos(az),
            dist * math.cos(el) * math.sin(az),
            dist * math.sin(el),
        )
        target = Vector(
            (
                rng.uniform(-obj_radius * 1.2, obj_radius * 1.2),
                rng.uniform(-obj_radius * 1.2, obj_radius * 1.2),
                rng.uniform(-obj_radius * 0.8, obj_radius * 0.8),
            )
        )
        point_camera_at(cam_obj, target)

        # Randomize lighting
        for lobj in lights:
            laz = rng.uniform(0, 2 * math.pi)
            lel = rng.uniform(0.15, 1.3)
            ldist = obj_radius * rng.uniform(10.0, 25.0)
            lobj.location = (
                ldist * math.cos(lel) * math.cos(laz),
                ldist * math.cos(lel) * math.sin(laz),
                ldist * math.sin(lel),
            )
            point_camera_at(lobj, Vector((0.0, 0.0, 0.0)))
            lobj.data.energy = rng.uniform(15.0, 180.0)
            lobj.data.color = (
                rng.uniform(0.85, 1.0),
                rng.uniform(0.85, 1.0),
                rng.uniform(0.80, 1.0),
            )

        # Compute exact YOLO bounding boxes at frame 0
        scene.frame_set(0)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        labels: list[str] = []
        for inst in instances:
            eval_obj = inst.evaluated_get(depsgraph)
            mesh = eval_obj.to_mesh()
            xs: list[float] = []
            ys: list[float] = []
            mw = eval_obj.matrix_world
            for v in mesh.vertices:
                co_ndc = world_to_camera_view(scene, cam_obj, mw @ v.co)
                if co_ndc.z > 0:
                    xs.append(co_ndc.x)
                    ys.append(co_ndc.y)
            eval_obj.to_mesh_clear()
            bbox = yolo_bbox_from_normalized_points(
                xs, ys, args.img_size, args.img_size, min_bbox_px=args.min_bbox_px
            )
            if bbox is not None:
                xc, yc, bw, bh = bbox
                labels.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        img_path = args.output_dir / "images" / split / f"{i:06d}.jpg"
        lbl_path = args.output_dir / "labels" / split / f"{i:06d}.txt"
        scene.render.filepath = str(img_path)
        bpy.ops.render.render(write_still=True)
        lbl_path.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")

        # Cleanup per-frame instances & distractors
        for obj in instances + distractors:
            bpy.data.objects.remove(obj, do_unlink=True)
        if i % 50 == 0 or i == args.num_images - 1:
            print(f"[blender] Rendered {i + 1}/{args.num_images} ({split})")

    print(f"[blender] Done! Dataset saved to {args.output_dir}")


if __name__ == "__main__":
    main()
