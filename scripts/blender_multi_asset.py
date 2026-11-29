#!/usr/bin/env python3
"""Stage 3 Multi-Asset Headless Blender Baker (Creatures, 3D World Props, and Procedural 2D VFX).

Usage:
  blender -b --factory-startup -P scripts/blender_multi_asset.py -- \
      --mode <creature|prop|vfx> \
      [--model <mesh.glb>] \
      --output <sheet.png> \
      --frames-dir <dir> \
      --meta <meta.json> \
      [--archetype quadruped|flyer|blob] \
      [--prop-style spin|hover|states|angles] \
      [--vfx-preset slash|explosion|campfire|magic] \
      [--view-side LEFT|RIGHT] \
      [--camera-mode side|topdown4|iso4|iso8] \
      [--animations walk,idle,action,...] \
      [--cel-shade] \
      [--emit-normals <normals.png>] \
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
    width_x = max(1e-3, max_v.x - min_v.x)
    depth_y = max(1e-3, max_v.y - min_v.y)
    height = max(1e-3, max_v.z - min_v.z)
    base_verts = np.array([list(v.co) for v in obj.data.vertices], dtype=np.float32)
    wing_mask = np.abs(base_verts[:, 0]) >= (0.24 * width_x)
    wing_y = float(np.median(base_verts[wing_mask, 1])) if np.any(wing_mask) else 0.0
    return obj, {
        "span": span,
        "width_x": width_x,
        "depth_y": depth_y,
        "height": height,
        "base_verts": base_verts,
        "wing_y": wing_y,
    }


def deform_flyer_wings(obj, info, flap_deg: float, sweep_deg: float, tip_lag_deg: float):
    """Smoothly articulates left/right wings around shoulder hinges in 3D without disturbing the
    torso, head, arms, or tail—giving winged creatures true flapping, sweeping, and wingtip whip.
    """
    base = info["base_verts"]
    if flap_deg == 0.0 and sweep_deg == 0.0 and tip_lag_deg == 0.0:
        obj.data.vertices.foreach_set("co", base.ravel())
        obj.data.update()
        return

    w = info["width_x"]
    h = info["height"]
    hy = info["wing_y"]
    hz = 0.66 * h

    x = base[:, 0]
    y = base[:, 1]
    z = base[:, 2]
    abs_x = np.abs(x)
    side = np.where(x >= 0.0, 1.0, -1.0)

    # Smooth C1 shoulder blend (`|x| in [0.13w..0.25w]`) while protecting lower hanging arms
    t_x = np.clip((abs_x - 0.13 * w) / max(1e-4, 0.12 * w), 0.0, 1.0)
    smooth_x = t_x * t_x * (3.0 - 2.0 * t_x)
    t_arm = np.clip((abs_x - 0.21 * w) / max(1e-4, 0.06 * w), 0.0, 1.0)
    t_high = np.clip((z - 0.50 * h) / max(1e-4, 0.12 * h), 0.0, 1.0)
    w_wing = smooth_x * np.maximum(t_arm, t_high)

    # Secondary flexible wingtip lag (`|x| in [0.30w..0.48w]`)
    t_tip = np.clip((abs_x - 0.30 * w) / max(1e-4, 0.18 * w), 0.0, 1.0)
    w_tip = t_tip * t_tip * (3.0 - 2.0 * t_tip)

    hx = side * (0.15 * w)
    dx = x - hx
    dy = y - hy
    dz = z - hz

    # 1. Up/down flap around Y-axis (symmetric across +X / -X wings)
    theta = side * (w_wing * math.radians(flap_deg) + w_tip * math.radians(tip_lag_deg))
    ct = np.cos(theta)
    st = np.sin(theta)
    dx1 = dx * ct - dz * st
    dz1 = dx * st + dz * ct

    # 2. Forward/backward sweep around Z-axis (power downstroke sweeps forward toward -Y)
    psi = side * (w_wing * math.radians(sweep_deg))
    cp = np.cos(psi)
    sp = np.sin(psi)
    dx2 = dx1 * cp + dy * sp
    dy2 = -dx1 * sp + dy * cp

    out = np.empty_like(base)
    out[:, 0] = hx + dx2
    out[:, 1] = hy + dy2
    out[:, 2] = hz + dz1
    obj.data.vertices.foreach_set("co", out.ravel())
    obj.data.update()


def camera_angles_for_mode(camera_mode: str, view_side: str, asset_mode: str, archetype: str = ""):
    """Returns ordered `(suffix_or_empty, yaw_deg, elevation_deg)` tuples matching humanoid conventions."""
    mode = (camera_mode or "side").lower()
    if mode == "topdown4":
        return [("s", -90.0, 28.0), ("w", 180.0, 28.0), ("e", 0.0, 28.0), ("n", 90.0, 28.0)]
    if mode == "iso4":
        return [("sw", -135.0, 30.0), ("se", -45.0, 30.0), ("nw", 135.0, 30.0), ("ne", 45.0, 30.0)]
    if mode == "iso8":
        return [
            ("s", -90.0, 30.0),
            ("sw", -135.0, 30.0),
            ("w", 180.0, 30.0),
            ("nw", 135.0, 30.0),
            ("n", 90.0, 30.0),
            ("ne", 45.0, 30.0),
            ("e", 0.0, 30.0),
            ("se", -45.0, 30.0),
        ]

    # Default 2D side-scroller view (`LEFT` = facing right, `RIGHT` = facing left)
    is_right = (view_side or "LEFT").upper() == "RIGHT"
    if asset_mode == "prop":
        # Mirror symmetrically across front (-90 deg) for 3/4 studio presentation
        return [("", -115.0 if is_right else -65.0, 26.0)]
    if asset_mode == "vfx":
        return [("", 90.0 if is_right else -90.0, 0.0)]
    if asset_mode == "creature" and archetype == "flyer":
        # Winged creatures present their full wingspan & face in a hero 3/4-front camera
        # mirrored across -90 deg front (`LEFT` = front-right, `RIGHT` = front-left) instead of
        # edge-on 90 deg profile where wings flatten into a thin sliver.
        return [("", -68.0 if is_right else -112.0, 12.0)]
    return [("", 0.0 if is_right else 180.0, 14.0)]


def aim_camera_and_lights(cam_obj, lights, target: Vector, yaw_deg: float, elev_deg: float, dist=14.0):
    elev = math.radians(elev_deg)
    yaw = math.radians(yaw_deg)
    cam_obj.location = target + Vector((
        dist * math.cos(elev) * math.cos(yaw),
        dist * math.cos(elev) * math.sin(yaw),
        dist * math.sin(elev),
    ))
    cam_obj.rotation_euler = (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()

    # Orbit key / fill / rim lights relative to active camera yaw so LEFT, RIGHT, and multi-angle
    # views are lit consistently with zero dark back-side shadows.
    key_yaw = yaw - math.radians(28.0)
    fill_yaw = yaw + math.radians(42.0)
    rim_yaw = yaw + math.radians(155.0)
    for lobj, lyaw, lelev in [
        (lights[0], key_yaw, elev + math.radians(22.0)),
        (lights[1], fill_yaw, elev - math.radians(8.0)),
        (lights[2], rim_yaw, math.radians(38.0)),
    ]:
        lobj.location = target + Vector((
            10.0 * math.cos(lelev) * math.cos(lyaw),
            10.0 * math.cos(lelev) * math.sin(lyaw),
            10.0 * math.sin(lelev),
        ))
        lobj.rotation_euler = (target - lobj.location).to_track_quat("-Z", "Y").to_euler()


def setup_ortho_studio(scene, span: float, elev_deg=14.0, yaw_deg=180.0, pad=1.42):
    target = Vector((0.0, 0.0, span * 0.48))
    cam_data = bpy.data.cameras.new("OrthoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = span * pad
    cam_obj = bpy.data.objects.new("OrthoCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    lights = []
    for lname, energy in [("Key", 3.6), ("Fill", 1.6), ("Rim", 1.3)]:
        ld = bpy.data.lights.new(lname, type="SUN")
        ld.energy = energy
        ld.use_shadow = False
        lo = bpy.data.objects.new(lname, ld)
        scene.collection.objects.link(lo)
        lights.append(lo)

    aim_camera_and_lights(cam_obj, lights, target, yaw_deg, elev_deg)

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[1].default_value = 0.65
    return cam_obj, lights, target


def apply_cel_shading(mesh_obj):
    """Converts Principled BSDF materials into quantized 3-band toon shading for stylized 2D sprites."""
    for slot in mesh_obj.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes or not mat.node_tree:
            continue
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        out_node = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if out_node is None or bsdf is None:
            continue
        try:
            s2rgb = nodes.new("ShaderNodeShaderToRGB")
            ramp = nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.interpolation = "CONSTANT"
            elems = ramp.color_ramp.elements
            elems[0].position = 0.0
            elems[0].color = (0.35, 0.33, 0.40, 1.0)
            elems[1].position = 0.42
            elems[1].color = (0.85, 0.85, 0.88, 1.0)
            hi = elems.new(0.80)
            hi.color = (1.0, 1.0, 1.0, 1.0)

            mix = nodes.new("ShaderNodeMixRGB")
            mix.blend_type = "MULTIPLY"
            mix.inputs[0].default_value = 0.85

            base_col_link = bsdf.inputs[0].links[0].from_socket if bsdf.inputs[0].is_linked else None
            links.new(bsdf.outputs[0], s2rgb.inputs[0])
            links.new(s2rgb.outputs[0], ramp.inputs[0])
            if base_col_link is not None:
                links.new(base_col_link, mix.inputs[1])
            else:
                mix.inputs[1].default_value = bsdf.inputs[0].default_value
            links.new(ramp.outputs[0], mix.inputs[2])
            links.new(mix.outputs[0], out_node.inputs[0])
        except Exception:
            pass


def build_camera_space_normal_material():
    """Creates an emission material encoding camera-space surface normals into `(R, G, B)`."""
    mat = bpy.data.materials.new("CameraSpaceNormalMat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    geom = nodes.new("ShaderNodeNewGeometry")
    vec_xf = nodes.new("ShaderNodeVectorTransform")
    vec_xf.vector_type = "NORMAL"
    vec_xf.convert_from = "WORLD"
    vec_xf.convert_to = "CAMERA"

    mul_add = nodes.new("ShaderNodeVectorMath")
    mul_add.operation = "MULTIPLY_ADD"
    mul_add.inputs[1].default_value = (0.5, 0.5, -0.5)
    mul_add.inputs[2].default_value = (0.5, 0.5, 0.5)

    links.new(geom.outputs["Normal"], vec_xf.inputs["Vector"])
    links.new(vec_xf.outputs["Vector"], mul_add.inputs[0])
    links.new(mul_add.outputs["Vector"], emit.inputs["Color"])
    links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
    return mat


def pack_grid_and_meta(
    rendered_rows,
    sheet_path: Path,
    meta_path: Path | None,
    frame_size: int,
    camera_mode: str = "side",
    output_tag: str = "OUTPUT",
):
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
    out_img = bpy.data.images.new(f"MultiAssetSheet_{output_tag}", width=sheet_w, height=sheet_h, alpha=True)
    out_img.pixels = pixels.flatten()
    out_img.filepath_raw = str(sheet_path)
    out_img.file_format = "PNG"
    out_img.save()
    print(f"[{output_tag}] {sheet_path.resolve()}", flush=True)

    if meta_path is not None:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps(
                {
                    "frame_width": fw,
                    "frame_height": fh,
                    "columns": max_cols,
                    "camera_mode": camera_mode,
                    "rows": rows_meta,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[META] {meta_path.resolve()}", flush=True)


def render_pose_plan(
    scene, obj, info, cam_obj, lights, target, pose_rows, frames_dir: Path, file_prefix=""
):
    """Renders a structured list of `(row_name, yaw, elev, [(fname, loc, rot, scale, wing?), ...])` poses."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    total = sum(len(r["frames"]) for r in pose_rows)
    done = 0
    has_wing_deform = info is not None and "base_verts" in info
    rendered_rows = []
    for row in pose_rows:
        aim_camera_and_lights(cam_obj, lights, target, row["yaw"], row["elev"])
        files, names = [], []
        for f in row["frames"]:
            if has_wing_deform:
                wing = f.get("wing")
                if wing is not None:
                    deform_flyer_wings(obj, info, wing[0], wing[1], wing[2])
                else:
                    deform_flyer_wings(obj, info, 0.0, 0.0, 0.0)
            obj.location = Vector(f["loc"])
            obj.rotation_euler = Euler(f["rot"], "XYZ")
            obj.scale = f["scale"]
            bpy.context.view_layer.update()

            fname = f["name"]
            fp = frames_dir / f"{file_prefix}{fname}.png"
            scene.render.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            files.append(fp)
            names.append(fname)

            done += 1
            print(
                "[PROGRESS] "
                + json.dumps({
                    "label": f"Rendering {file_prefix}{fname}",
                    "current": done,
                    "total": total,
                }),
                flush=True,
            )
            print(f"[STAGE] Rendered frame {done}/{total}: {file_prefix}{fname}.png", flush=True)
        rendered_rows.append({"name": row["name"], "files": files, "names": names})
    return rendered_rows


def build_prop_pose_plan(info, prop_style: str, camera_mode: str, view_side: str):
    span = info["span"]
    angles = (
        camera_angles_for_mode("side", view_side, "prop")
        if prop_style == "angles"
        else camera_angles_for_mode(camera_mode, view_side, "prop")
    )
    pose_rows = []

    for dir_suffix, yaw_deg, elev_deg in angles:
        if prop_style == "spin":
            frames = []
            for i in range(8):
                ang = 2.0 * math.pi * (i / 8.0)
                base_name = f"spin_{i:02d}"
                frames.append({
                    "name": f"{base_name}_{dir_suffix}" if dir_suffix else base_name,
                    "loc": (0.0, 0.0, math.sin(ang * 2.0) * span * 0.03),
                    "rot": (0.0, 0.0, ang),
                    "scale": (1.0, 1.0, 1.0),
                })
            row_name = f"spin_{dir_suffix}" if dir_suffix else "spin"
            pose_rows.append({"name": row_name, "yaw": yaw_deg, "elev": elev_deg, "frames": frames})
        elif prop_style == "hover":
            frames = []
            for i in range(6):
                ph = 2.0 * math.pi * (i / 6.0)
                base_name = f"hover_{i:02d}"
                frames.append({
                    "name": f"{base_name}_{dir_suffix}" if dir_suffix else base_name,
                    "loc": (0.0, 0.0, (0.06 + 0.05 * math.sin(ph)) * span),
                    "rot": (0.06 * math.cos(ph), 0.0, 0.12 * math.sin(ph)),
                    "scale": (1.0, 1.0, 1.0),
                })
            row_name = f"hover_{dir_suffix}" if dir_suffix else "hover"
            pose_rows.append({"name": row_name, "yaw": yaw_deg, "elev": elev_deg, "frames": frames})
        elif prop_style == "states":
            states = [
                ("state_closed", (1.0, 1.0, 1.0), 0.0),
                ("state_anticipation", (1.08, 1.08, 0.88), -0.05),
                ("state_burst", (0.94, 0.94, 1.14), 0.08),
                ("state_active", (1.03, 1.03, 1.02), 0.0),
            ]
            frames = []
            for fname, sc, tilt in states:
                frames.append({
                    "name": f"{fname}_{dir_suffix}" if dir_suffix else fname,
                    "loc": (0.0, 0.0, 0.0),
                    "rot": (tilt, 0.0, 0.0),
                    "scale": sc,
                })
            row_name = f"states_{dir_suffix}" if dir_suffix else "states"
            pose_rows.append({"name": row_name, "yaw": yaw_deg, "elev": elev_deg, "frames": frames})
        else:
            frames = []
            for lbl, y_ang in [("front", 0.0), ("three_quarter", 45.0), ("side", 90.0), ("back", 180.0)]:
                frames.append({
                    "name": f"angle_{lbl}",
                    "loc": (0.0, 0.0, 0.0),
                    "rot": (0.0, 0.0, math.radians(y_ang)),
                    "scale": (1.0, 1.0, 1.0),
                })
            pose_rows.append({"name": "angles", "yaw": yaw_deg, "elev": elev_deg, "frames": frames})
    return pose_rows


def _build_creature_clip_frames(clip_name: str, archetype: str, h: float):
    """Generates procedural keyframe transforms `(loc, rot, scale, wing?)` for a creature clip."""
    key = clip_name.strip().lower()
    is_flyer = archetype == "flyer"
    frames = []

    if key in ("idle",):
        for i in range(4):
            ph = 2.0 * math.pi * (i / 4.0)
            if is_flyer:
                # Airborne creatures maintain steady hovering wing beats in idle
                flap_deg = 22.0 * math.sin(ph)
                tip_lag_deg = 10.0 * math.sin(ph - 1.1)
                sweep_deg = -12.0 * math.sin(ph)
                bob_z = (0.06 + 0.045 * math.cos(ph)) * h
                frames.append({
                    "name": f"idle_{i:02d}",
                    "loc": (0.0, 0.0, bob_z),
                    "rot": (0.04 * math.sin(ph), 0.0, 0.0),
                    "scale": (1.0, 1.0, 1.0),
                    "wing": (flap_deg, sweep_deg, tip_lag_deg),
                })
            else:
                br = 1.0 + 0.045 * math.sin(ph)
                frames.append({
                    "name": f"idle_{i:02d}",
                    "loc": (0.0, 0.0, 0.0),
                    "rot": (0.0, 0.0, 0.0),
                    "scale": (1.0 / math.sqrt(br), 1.0 / math.sqrt(br), br),
                })
    elif key in (
        "action",
        "slash",
        "attack",
        "bite",
        "strike",
        "lunge",
        "dive_lunge",
        "flying_lunge",
        "shoot",
        "cast",
    ):
        if is_flyer:
            # Flare wings high/back -> violent forward downstroke dive lunge -> follow-through -> hover
            poses = [
                ((0.0, 0.04 * h, 0.11 * h), (-0.16, 0.0, 0.0), (1.0, 1.0, 1.0), (36.0, -24.0, 12.0)),
                ((0.0, -0.07 * h, 0.03 * h), (0.22, 0.0, 0.0), (1.03, 1.03, 0.97), (-38.0, 28.0, -16.0)),
                ((0.0, -0.03 * h, 0.05 * h), (0.10, 0.0, 0.0), (1.01, 1.01, 0.99), (-16.0, 12.0, -10.0)),
                ((0.0, 0.0, 0.07 * h), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (8.0, -4.0, 4.0)),
            ]
            for i, (loc, rot, sc, wing) in enumerate(poses):
                frames.append({"name": f"{key}_{i:02d}", "loc": loc, "rot": rot, "scale": sc, "wing": wing})
        else:
            # Anticipation coil-back -> explosive forward lunge/strike -> follow-through -> recovery
            poses = [
                ((0.0, 0.05 * h, 0.02 * h), (-0.16, 0.0, 0.0), (0.96, 0.94, 1.07)),
                ((0.0, -0.08 * h, 0.04 * h), (0.22, 0.0, 0.0), (1.04, 1.10, 0.94)),
                ((0.0, -0.04 * h, 0.02 * h), (0.11, 0.0, 0.0), (1.02, 1.05, 0.97)),
                ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
            ]
            for i, (loc, rot, sc) in enumerate(poses):
                frames.append({"name": f"{key}_{i:02d}", "loc": loc, "rot": rot, "scale": sc})
    elif key in ("hurt",):
        if is_flyer:
            poses = [
                ((0.0, 0.07 * h, 0.08 * h), (-0.24, 0.0, 0.06), (1.0, 1.0, 1.0), (30.0, -26.0, 14.0)),
                ((0.0, 0.04 * h, 0.05 * h), (-0.12, 0.0, -0.05), (1.0, 1.0, 1.0), (-12.0, 8.0, -6.0)),
                ((0.0, 0.0, 0.06 * h), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (6.0, -4.0, 2.0)),
            ]
            for i, (loc, rot, sc, wing) in enumerate(poses):
                frames.append({"name": f"hurt_{i:02d}", "loc": loc, "rot": rot, "scale": sc, "wing": wing})
        else:
            poses = [
                ((0.0, 0.09 * h, 0.03 * h), (-0.24, 0.0, 0.06), (1.08, 0.90, 0.94)),
                ((0.0, 0.05 * h, 0.01 * h), (-0.12, 0.0, -0.05), (1.03, 0.96, 0.98)),
                ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
            ]
            for i, (loc, rot, sc) in enumerate(poses):
                frames.append({"name": f"hurt_{i:02d}", "loc": loc, "rot": rot, "scale": sc})
    elif key in ("death",):
        if is_flyer:
            poses = [
                ((0.0, 0.04 * h, 0.06 * h), (-0.20, 0.0, 0.08), (1.0, 1.0, 1.0), (-18.0, 10.0, -10.0)),
                ((0.0, 0.06 * h, 0.02 * h), (-0.55, 0.0, 0.20), (1.02, 1.02, 0.86), (-42.0, 22.0, -18.0)),
                ((0.0, 0.08 * h, 0.0), (-1.05, 0.0, 0.35), (1.06, 1.04, 0.65), (-58.0, 30.0, -22.0)),
                ((0.0, 0.09 * h, 0.0), (-1.35, 0.0, 0.45), (1.10, 1.06, 0.50), (-64.0, 34.0, -24.0)),
            ]
            for i, (loc, rot, sc, wing) in enumerate(poses):
                frames.append({"name": f"death_{i:02d}", "loc": loc, "rot": rot, "scale": sc, "wing": wing})
        else:
            poses = [
                ((0.0, 0.04 * h, 0.03 * h), (-0.22, 0.0, 0.08), (1.02, 0.98, 0.96)),
                ((0.0, 0.07 * h, 0.0), (-0.65, 0.0, 0.25), (1.06, 1.04, 0.78)),
                ((0.0, 0.09 * h, 0.0), (-1.15, 0.0, 0.45), (1.12, 1.08, 0.56)),
                ((0.0, 0.10 * h, 0.0), (-1.45, 0.0, 0.55), (1.16, 1.12, 0.42)),
            ]
            for i, (loc, rot, sc) in enumerate(poses):
                frames.append({"name": f"death_{i:02d}", "loc": loc, "rot": rot, "scale": sc})
    else:
        # Locomotion (`fly`, `swoop`, `slither`, `bounce`, `stride`, `pounce`, `walk`, `run`, ...)
        amp = 1.35 if key in ("run", "dash", "swoop", "pounce") else 1.0
        n_frames = 6
        for i in range(n_frames):
            ph = 2.0 * math.pi * (i / n_frames)
            if is_flyer:
                # Full articulated power wingbeat: upstroke (+flap, -sweep) -> downstroke (-flap, +sweep)
                flap_deg = 36.0 * min(1.2, amp) * math.sin(ph)
                tip_lag_deg = 18.0 * min(1.2, amp) * math.sin(ph - 1.15)
                sweep_deg = -22.0 * min(1.2, amp) * math.sin(ph)
                # Body lifts right after power downstroke (phase-lagged vertical bob)
                bob_z = (0.07 + 0.065 * amp * math.sin(ph - 1.4)) * h
                pitch_x = (0.14 if key == "swoop" else 0.09) * amp * math.cos(ph)
                frames.append({
                    "name": f"{key}_{i:02d}",
                    "loc": (0.0, 0.0, bob_z),
                    "rot": (pitch_x, 0.0, 0.0),
                    "scale": (1.0, 1.0, 1.0),
                    "wing": (flap_deg, sweep_deg, tip_lag_deg),
                })
            elif key == "slither":
                # Low undulating S-wave glide with rhythmic stretch/compress (serpents, slugs, oozes)
                wave = math.sin(ph)
                stretch = math.cos(ph)
                frames.append({
                    "name": f"{key}_{i:02d}",
                    "loc": (0.0, -0.025 * h * wave, 0.0),
                    "rot": (0.04 * stretch, 0.0, 0.16 * wave),
                    "scale": (1.0 - 0.08 * stretch, 1.0 + 0.10 * stretch, 1.0 - 0.03 * stretch),
                })
            elif archetype == "blob" or key == "bounce":
                sq = 1.0 + 0.20 * amp * math.sin(ph)
                inv = 1.0 / math.sqrt(max(0.4, sq))
                frames.append({
                    "name": f"{key}_{i:02d}",
                    "loc": (0.0, 0.0, max(0.0, math.sin(ph)) * 0.12 * amp * h),
                    "rot": (0.0, 0.0, 0.0),
                    "scale": (inv, inv, sq),
                })
            else:
                gallop = math.sin(ph)
                lift = (0.11 if key == "pounce" else 0.06) * amp
                frames.append({
                    "name": f"{key}_{i:02d}",
                    "loc": (0.0, 0.0, abs(math.cos(ph)) * lift * h),
                    "rot": (0.14 * amp * gallop, 0.0, 0.0),
                    "scale": (1.0, 1.0 + 0.06 * amp * gallop, 1.0 - 0.04 * amp * gallop),
                })
    return frames


def build_creature_pose_plan(info, archetype: str, camera_mode: str, view_side: str, animations_csv: str):
    h = info["span"]
    angles = camera_angles_for_mode(camera_mode, view_side, "creature", archetype=archetype)

    default_move = "fly" if archetype == "flyer" else ("slither" if archetype == "blob" else "stride")
    if animations_csv and animations_csv.strip():
        clips = [c.strip().lower() for c in animations_csv.split(",") if c.strip()]
    else:
        clips = [default_move, "idle"]

    pose_rows = []
    for clip in clips:
        base_frames = _build_creature_clip_frames(clip, archetype, h)
        for dir_suffix, yaw_deg, elev_deg in angles:
            row_name = f"{clip}_{dir_suffix}" if dir_suffix else clip
            frames = []
            for f in base_frames:
                entry = {
                    "name": f"{f['name']}_{dir_suffix}" if dir_suffix else f["name"],
                    "loc": f["loc"],
                    "rot": f["rot"],
                    "scale": f["scale"],
                }
                if "wing" in f:
                    entry["wing"] = f["wing"]
                frames.append(entry)
            pose_rows.append({"name": row_name, "yaw": yaw_deg, "elev": elev_deg, "frames": frames})
    return pose_rows


def bake_procedural_vfx(scene, preset: str, frames_dir: Path, camera_mode: str, view_side: str):
    angles = camera_angles_for_mode(camera_mode, view_side, "vfx")
    _, init_yaw, init_elev = angles[0]
    cam_obj, lights, target = setup_ortho_studio(scene, 2.2, elev_deg=init_elev, yaw_deg=init_yaw, pad=1.25)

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
    vfx_obj.rotation_mode = "XYZ"
    vfx_obj.data.materials.append(mat)
    base_loc = tuple(vfx_obj.location)

    num_frames = 6
    pose_rows = []
    for dir_suffix, yaw_deg, elev_deg in angles:
        frames = []
        for i in range(num_frames):
            t = i / max(1, num_frames - 1)
            if preset == "campfire":
                ph = 2.0 * math.pi * (i / num_frames)
                sc = (1.0 + 0.12 * math.sin(ph), 1.0, 1.0 + 0.18 * math.cos(ph))
                rot = (0.0, 0.08 * math.sin(ph), ph * 0.5)
            elif preset == "slash":
                ang = -1.2 + 2.4 * t
                s = math.sin(math.pi * (0.15 + 0.80 * t))
                sc = (max(0.15, s), 0.25, max(0.15, s * 1.15))
                rot = (math.radians(90.0), ang, 0.0)
            else:
                s = math.sin(math.pi * min(0.95, 0.18 + 0.82 * t)) * 1.35
                sc = (max(0.12, s), max(0.12, s), max(0.12, s))
                rot = (t * 1.8, t * 1.2, t * 2.4)
            base_name = f"{preset}_{i:02d}"
            frames.append({
                "name": f"{base_name}_{dir_suffix}" if dir_suffix else base_name,
                "loc": base_loc,
                "rot": rot,
                "scale": sc,
            })
        row_name = f"{preset}_{dir_suffix}" if dir_suffix else preset
        pose_rows.append({"name": row_name, "yaw": yaw_deg, "elev": elev_deg, "frames": frames})

    return render_pose_plan(scene, vfx_obj, None, cam_obj, lights, target, pose_rows, frames_dir)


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
    p.add_argument("--view-side", choices=["LEFT", "RIGHT"], default="LEFT")
    p.add_argument("--camera-mode", choices=["side", "topdown4", "iso4", "iso8"], default="side")
    p.add_argument("--animations", default="")
    p.add_argument("--cel-shade", action="store_true")
    p.add_argument("--emit-normals", type=Path, default=None)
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
        rows = bake_procedural_vfx(scene, args.vfx_preset, args.frames_dir, args.camera_mode, args.view_side)
        pack_grid_and_meta(rows, args.output, args.meta, args.frame_size, camera_mode=args.camera_mode)
        return

    if args.model is None or not args.model.is_file():
        print(f"Error: --model is required for mode '{args.mode}'", file=sys.stderr, flush=True)
        sys.exit(1)

    print(f"[STAGE] Importing 3D model: {args.model}", flush=True)
    obj, info = import_single_mesh(args.model)
    if args.cel_shade:
        apply_cel_shading(obj)

    if args.mode == "creature":
        pose_rows = build_creature_pose_plan(
            info, args.archetype, args.camera_mode, args.view_side, args.animations
        )
    else:
        pose_rows = build_prop_pose_plan(info, args.prop_style, args.camera_mode, args.view_side)

    first = pose_rows[0]
    cam_obj, lights, target = setup_ortho_studio(
        scene, info["span"], elev_deg=first["elev"], yaw_deg=first["yaw"]
    )
    rows = render_pose_plan(scene, obj, info, cam_obj, lights, target, pose_rows, args.frames_dir)
    pack_grid_and_meta(rows, args.output, args.meta, args.frame_size, camera_mode=args.camera_mode)

    if args.emit_normals is not None:
        print("[STAGE] Rendering matching camera-space 2D normal map spritesheet...", flush=True)
        orig_mats = list(obj.data.materials)
        norm_mat = build_camera_space_normal_material()
        obj.data.materials.clear()
        obj.data.materials.append(norm_mat)
        scene.view_settings.view_transform = "Standard"
        norm_rows = render_pose_plan(
            scene, obj, info, cam_obj, lights, target, pose_rows, args.frames_dir, file_prefix="norm_"
        )
        obj.data.materials.clear()
        for m in orig_mats:
            obj.data.materials.append(m)
        pack_grid_and_meta(
            norm_rows,
            args.emit_normals,
            meta_path=None,
            frame_size=args.frame_size,
            camera_mode=args.camera_mode,
            output_tag="NORMAL_OUTPUT",
        )


if __name__ == "__main__":
    main()
