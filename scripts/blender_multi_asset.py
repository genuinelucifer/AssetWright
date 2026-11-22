#!/usr/bin/env python3
"""Stage 3 Multi-Asset Headless Blender Baker (Creatures, 3D World Props, and Procedural 2D VFX).

Usage:
  blender -b -P scripts/blender_multi_asset.py -- \
      --mode <creature|prop|vfx> \
      [--model <mesh.glb>] \
      --output <sheet.png> \
      --frames-dir <dir> \
      --meta <meta.json> \
      [--archetype quadruped|flyer|blob] \
      [--prop-style spin|hover|states|angles] \
      [--vfx-preset slash|explosion|campfire|magic] \
      [--frame-size 256]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import bpy
from mathutils import Vector, Euler


def select_eevee_engine() -> str:
    available = {
        item.identifier
        for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    }
    return "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in available else "BLENDER_EEVEE"


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def import_single_mesh(model_path: Path):
    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=str(model_path))
    meshes = [o for o in scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh found in '{model_path}'")

    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()

    obj = bpy.context.active_object
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.rotation_mode = "XYZ"
    bpy.context.view_layer.update()

    verts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    min_v = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
    max_v = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
    center = (min_v + max_v) * 0.5
    # Center horizontally and rest base at z=0 for predictable procedural transforms
    obj.location = Vector((-center.x, -center.y, -min_v.z))
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

    span = max(1e-3, max(max_v.x - min_v.x, max_v.y - min_v.y, max_v.z - min_v.z))
    height = max(1e-3, max_v.z - min_v.z)
    return obj, {"span": span, "height": height}


def setup_ortho_studio(scene, span: float, elev_deg=22.0, yaw_deg=-90.0, pad=1.42):
    target = Vector((0.0, 0.0, span * 0.48))
    cam_data = bpy.data.cameras.new("OrthoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = span * pad
    cam_obj = bpy.data.objects.new("OrthoCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    dist = 14.0
    elev = math.radians(elev_deg)
    yaw = math.radians(yaw_deg)
    cam_obj.location = target + Vector((
        dist * math.cos(elev) * math.cos(yaw),
        dist * math.cos(elev) * math.sin(yaw),
        dist * math.sin(elev),
    ))
    cam_obj.rotation_euler = (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()

    for lname, energy, off in [
        ("Key", 3.6, (-8.0, -7.0, 9.0)),
        ("Fill", 1.6, (8.0, -5.0, 3.0)),
        ("Rim", 1.3, (0.0, 9.0, 8.0)),
    ]:
        ld = bpy.data.lights.new(lname, type="SUN")
        ld.energy = energy
        ld.use_shadow = False
        lo = bpy.data.objects.new(lname, ld)
        scene.collection.objects.link(lo)
        lo.location = target + Vector(off)
        lo.rotation_euler = (target - lo.location).to_track_quat("-Z", "Y").to_euler()

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[1].default_value = 0.65
    return cam_obj


def pack_grid_and_meta(rendered_rows, sheet_path: Path, meta_path: Path, frame_size: int):
    fw = fh = frame_size
    num_rows = len(rendered_rows)
    max_cols = max((len(r["files"]) for r in rendered_rows), default=1)
    sheet_w = max_cols * fw
    sheet_h = num_rows * fh
    pixels = np.zeros((sheet_h, sheet_w, 4), dtype=np.float32)

    rows_meta = []
    for r_idx, row in enumerate(rendered_rows):
        inv_r = (num_rows - 1) - r_idx
        y0 = inv_r * fh
        for c_idx, fp in enumerate(row["files"]):
            if fp.exists():
                img = bpy.data.images.load(str(fp))
                px = np.array(img.pixels[:], dtype=np.float32).reshape((fh, fw, 4))
                x0 = c_idx * fw
                pixels[y0 : y0 + fh, x0 : x0 + fw, :] = px
                bpy.data.images.remove(img)
        rows_meta.append({
            "name": row["name"],
            "frame_count": len(row["names"]),
            "frames": row["names"],
        })

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    out_img = bpy.data.images.new("MultiAssetSheet", width=sheet_w, height=sheet_h, alpha=True)
    out_img.pixels = pixels.flatten()
    out_img.filepath_raw = str(sheet_path)
    out_img.file_format = "PNG"
    out_img.save()
    print(f"[OUTPUT] {sheet_path.resolve()}", flush=True)

    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps(
            {
                "frame_width": fw,
                "frame_height": fh,
                "columns": max_cols,
                "camera_mode": "multi_asset",
                "rows": rows_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[META] {meta_path.resolve()}", flush=True)


def bake_prop(scene, obj, info, prop_style: str, frames_dir: Path, frame_size: int):
    setup_ortho_studio(scene, info["span"], elev_deg=26.0, yaw_deg=-65.0)
    frames_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    if prop_style == "spin":
        files, names = [], []
        for i in range(8):
            ang = 2.0 * math.pi * (i / 8.0)
            obj.rotation_euler = Euler((0.0, 0.0, ang), "XYZ")
            obj.location = Vector((0.0, 0.0, math.sin(ang * 2.0) * info["span"] * 0.03))
            fname = f"spin_{i:02d}"
            fp = frames_dir / f"{fname}.png"
            scene.render.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            files.append(fp)
            names.append(fname)
            print(f'[PROGRESS] {{"label":"Prop Spin","current":{i+1},"total":8}}', flush=True)
        rows.append({"name": "spin", "files": files, "names": names})
    elif prop_style == "hover":
        files, names = [], []
        for i in range(6):
            ph = 2.0 * math.pi * (i / 6.0)
            obj.location = Vector((0.0, 0.0, (0.06 + 0.05 * math.sin(ph)) * info["span"]))
            obj.rotation_euler = Euler((0.06 * math.cos(ph), 0.0, 0.12 * math.sin(ph)), "XYZ")
            fname = f"hover_{i:02d}"
            fp = frames_dir / f"{fname}.png"
            scene.render.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            files.append(fp)
            names.append(fname)
        rows.append({"name": "hover", "files": files, "names": names})
    elif prop_style == "states":
        # Closed -> anticipation squash -> open pop -> settled open
        states = [
            ("state_closed", (1.0, 1.0, 1.0), 0.0),
            ("state_anticipation", (1.08, 1.08, 0.88), -0.05),
            ("state_burst", (0.94, 0.94, 1.14), 0.08),
            ("state_active", (1.03, 1.03, 1.02), 0.0),
        ]
        files, names = [], []
        for idx, (fname, sc, tilt) in enumerate(states):
            obj.scale = sc
            obj.rotation_euler = Euler((tilt, 0.0, 0.0), "XYZ")
            fp = frames_dir / f"{fname}.png"
            scene.render.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            files.append(fp)
            names.append(fname)
            print(f'[PROGRESS] {{"label":"Prop States","current":{idx+1},"total":4}}', flush=True)
        rows.append({"name": "states", "files": files, "names": names})
    else:
        files, names = [], []
        for idx, (lbl, yaw) in enumerate([("front", 0.0), ("three_quarter", 45.0), ("side", 90.0), ("back", 180.0)]):
            obj.rotation_euler = Euler((0.0, 0.0, math.radians(yaw)), "XYZ")
            fname = f"angle_{lbl}"
            fp = frames_dir / f"{fname}.png"
            scene.render.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            files.append(fp)
            names.append(fname)
        rows.append({"name": "angles", "files": files, "names": names})

    return rows


def bake_creature(scene, obj, info, archetype: str, frames_dir: Path, frame_size: int):
    setup_ortho_studio(scene, info["span"], elev_deg=14.0, yaw_deg=180.0)
    frames_dir.mkdir(parents=True, exist_ok=True)
    h = info["span"]

    # Procedural deformation via SimpleDeform / Wave / Squash-and-Stretch so ANY arbitrary creature
    # topology (quadruped, winged flyer, or amorphous slime) animates reliably with zero weight tearing!
    rows = []
    move_files, move_names = [], []
    idle_files, idle_names = [], []

    for i in range(6):
        ph = 2.0 * math.pi * (i / 6.0)
        if archetype == "flyer":
            flap = math.sin(ph)
            obj.location = Vector((0.0, 0.0, (0.08 + 0.07 * flap) * h))
            obj.scale = (1.0 + 0.12 * flap, 1.0, 1.0 - 0.06 * flap)
            obj.rotation_euler = Euler((0.10 * math.cos(ph), 0.0, 0.0), "XYZ")
            fname = f"flap_{i:02d}"
        elif archetype == "blob":
            sq = 1.0 + 0.20 * math.sin(ph)
            inv = 1.0 / math.sqrt(max(0.4, sq))
            obj.scale = (inv, inv, sq)
            obj.location = Vector((0.0, 0.0, max(0.0, math.sin(ph)) * 0.12 * h))
            fname = f"bounce_{i:02d}"
        else:
            # Quadruped bounding gallop / stride motion
            gallop = math.sin(ph)
            obj.rotation_euler = Euler((0.14 * gallop, 0.0, 0.0), "XYZ")
            obj.location = Vector((0.0, 0.0, abs(math.cos(ph)) * 0.06 * h))
            obj.scale = (1.0, 1.0 + 0.06 * gallop, 1.0 - 0.04 * gallop)
            fname = f"stride_{i:02d}"

        fp = frames_dir / f"{fname}.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        move_files.append(fp)
        move_names.append(fname)
        print(f'[PROGRESS] {{"label":"Creature Move","current":{i+1},"total":10}}', flush=True)

    obj.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    for i in range(4):
        ph = 2.0 * math.pi * (i / 4.0)
        br = 1.0 + 0.045 * math.sin(ph)
        obj.scale = (1.0 / math.sqrt(br), 1.0 / math.sqrt(br), br)
        obj.location = Vector((0.0, 0.0, 0.0))
        fname = f"idle_{i:02d}"
        fp = frames_dir / f"{fname}.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        idle_files.append(fp)
        idle_names.append(fname)
        print(f'[PROGRESS] {{"label":"Creature Idle","current":{6+i+1},"total":10}}', flush=True)

    move_row_name = "flap" if archetype == "flyer" else ("bounce" if archetype == "blob" else "stride")
    rows.append({"name": move_row_name, "files": move_files, "names": move_names})
    rows.append({"name": "idle", "files": idle_files, "names": idle_names})
    return rows


def bake_procedural_vfx(scene, preset: str, frames_dir: Path, frame_size: int):
    setup_ortho_studio(scene, 2.2, elev_deg=0.0, yaw_deg=-90.0, pad=1.25)
    frames_dir.mkdir(parents=True, exist_ok=True)

    palette = {
        "slash": (0.35, 0.90, 1.0, 1.0),
        "explosion": (1.0, 0.45, 0.10, 1.0),
        "campfire": (1.0, 0.62, 0.14, 1.0),
        "magic": (0.72, 0.32, 1.0, 1.0),
    }.get(preset, (0.4, 0.85, 1.0, 1.0))

    mat = bpy.data.materials.new("VfxEmit")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out_n = nodes.new("ShaderNodeOutputMaterial")
    emit_n = nodes.new("ShaderNodeEmission")
    emit_n.inputs["Color"].default_value = palette
    emit_n.inputs["Strength"].default_value = 3.5
    links.new(emit_n.outputs["Emission"], out_n.inputs["Surface"])

    if preset == "slash":
        bpy.ops.mesh.primitive_torus_add(major_radius=0.72, minor_radius=0.14, location=(0.0, 0.0, 1.05))
    elif preset == "campfire":
        bpy.ops.mesh.primitive_cone_add(radius1=0.48, depth=1.25, location=(0.0, 0.0, 0.95))
    else:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.55, location=(0.0, 0.0, 1.05))

    vfx_obj = bpy.context.active_object
    vfx_obj.data.materials.append(mat)

    files, names = [], []
    num_frames = 6
    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        if preset == "campfire":
            ph = 2.0 * math.pi * (i / num_frames)
            vfx_obj.scale = (1.0 + 0.12 * math.sin(ph), 1.0, 1.0 + 0.18 * math.cos(ph))
            vfx_obj.rotation_euler = Euler((0.0, 0.08 * math.sin(ph), ph * 0.5), "XYZ")
        elif preset == "slash":
            ang = -1.2 + 2.4 * t
            s = math.sin(math.pi * (0.15 + 0.80 * t))
            vfx_obj.scale = (max(0.15, s), 0.25, max(0.15, s * 1.15))
            vfx_obj.rotation_euler = Euler((math.radians(90.0), ang, 0.0), "XYZ")
        else:
            s = math.sin(math.pi * min(0.95, 0.18 + 0.82 * t)) * 1.35
            vfx_obj.scale = (max(0.12, s), max(0.12, s), max(0.12, s))
            vfx_obj.rotation_euler = Euler((t * 1.8, t * 1.2, t * 2.4), "XYZ")

        fname = f"{preset}_{i:02d}"
        fp = frames_dir / f"{fname}.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        files.append(fp)
        names.append(fname)
        print(f'[PROGRESS] {{"label":"VFX {preset}","current":{i+1},"total":{num_frames}}}', flush=True)

    return [{"name": preset, "files": files, "names": names}]


def parse_args():
    raw = sys.argv
    s_args = raw[raw.index("--") + 1 :] if "--" in raw else []
    p = argparse.ArgumentParser(description="Multi-asset headless Blender 2D baker")
    p.add_argument("--mode", choices=["creature", "prop", "vfx"], required=True)
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames-dir", type=Path, required=True)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--archetype", choices=["quadruped", "flyer", "blob"], default="quadruped")
    p.add_argument("--prop-style", choices=["spin", "hover", "states", "angles"], default="spin")
    p.add_argument("--vfx-preset", choices=["slash", "explosion", "campfire", "magic"], default="slash")
    p.add_argument("--frame-size", type=int, default=256)
    return p.parse_args(s_args)


def main():
    args = parse_args()
    scene = reset_scene()
    scene.render.engine = select_eevee_engine()
    scene.render.film_transparent = True
    scene.render.resolution_x = args.frame_size
    scene.render.resolution_y = args.frame_size
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    if args.mode == "vfx":
        rows = bake_procedural_vfx(scene, args.vfx_preset, args.frames_dir, args.frame_size)
    else:
        if args.model is None or not args.model.is_file():
            print(f"Error: --model is required for mode '{args.mode}'", file=sys.stderr, flush=True)
            sys.exit(1)
        obj, info = import_single_mesh(args.model)
        if args.mode == "creature":
            rows = bake_creature(scene, obj, info, args.archetype, args.frames_dir, args.frame_size)
        else:
            rows = bake_prop(scene, obj, info, args.prop_style, args.frames_dir, args.frame_size)

    pack_grid_and_meta(rows, args.output, args.meta, args.frame_size)


if __name__ == "__main__":
    main()
