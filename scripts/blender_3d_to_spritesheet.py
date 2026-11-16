#!/usr/bin/env python3
"""Stage 3: Headless Blender procedural A-pose humanoid auto-rigging & RGBA spritesheet baker.

Usage:
  blender -b -P scripts/blender_3d_to_spritesheet.py -- <model.glb> [options]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector, Euler, Matrix

# Rest mesh is in a ~40-deg A-pose.
# ~0.40 rad (~23 deg) inward adduction brings the arms cleanly down to the sides.
BASE_ARM_ADDUCTION = 0.40


def generate_walk_cycle(num_frames=6, stride_angle=0.36, arm_swing_amplitude=0.45):
    """Generates a grounded 2-step walk cycle with subtle foot lift and natural stride."""
    frames = []
    for i in range(num_frames):
        phase = 2.0 * math.pi * (i / num_frames)
        sin_p = math.sin(phase)
        cos_p = math.cos(phase)

        thigh_l = stride_angle * sin_p
        thigh_r = -stride_angle * sin_p

        shin_l = 0.05 + 0.45 * (max(0.0, -cos_p) ** 1.3)
        shin_r = 0.05 + 0.45 * (max(0.0, cos_p) ** 1.3)

        arm_l = -arm_swing_amplitude * sin_p
        arm_r = arm_swing_amplitude * sin_p

        elbow_l = 0.22 + 0.30 * max(0.0, -sin_p)
        elbow_r = 0.22 + 0.30 * max(0.0, sin_p)

        arm_down_l = BASE_ARM_ADDUCTION - (0.04 * abs(sin_p))
        arm_down_r = BASE_ARM_ADDUCTION - (0.04 * abs(sin_p))

        frames.append({
            "name": f"walk_{i:02d}",
            "thigh_l": thigh_l,
            "thigh_r": thigh_r,
            "shin_l": shin_l,
            "shin_r": shin_r,
            "arm_l": arm_l,
            "arm_r": arm_r,
            "elbow_l": elbow_l,
            "elbow_r": elbow_r,
            "arm_down_l": arm_down_l,
            "arm_down_r": arm_down_r,
            "bob": -0.016 * (1.0 - abs(cos_p)),
            "lean": 0.05 + 0.015 * abs(sin_p),
            "head_pitch": -0.02 * cos_p,
        })
    return frames


def generate_idle_cycle(num_frames=4):
    """Generates a 4-frame combat-ready breathing idle loop."""
    frames = []
    for i in range(num_frames):
        phase = 2.0 * math.pi * (i / num_frames)
        breath = math.sin(phase)
        lag = math.sin(phase - 0.8)

        squash = 1.0 + (0.022 * breath)
        knee_bend = 0.15 * (1.0 - breath)

        frames.append({
            "name": f"idle_{i:02d}",
            "squash": squash,
            "thigh_l": knee_bend * 0.50,
            "thigh_r": knee_bend * 0.38,
            "shin_l": knee_bend,
            "shin_r": knee_bend * 0.85,
            "arm_down_l": BASE_ARM_ADDUCTION - (0.06 * breath),
            "arm_down_r": BASE_ARM_ADDUCTION - (0.06 * breath),
            "arm_l": 0.10 * lag,
            "arm_r": 0.08 * lag,
            "elbow_l": 0.32 + (0.18 * (1.0 - lag)),
            "elbow_r": 0.28 + (0.18 * (1.0 - lag)),
            "bob": -0.020 * (1.0 - breath),
            "lean": 0.05 + (0.03 * (1.0 - breath)),
            "head_pitch": 0.06 * lag,
        })
    return frames


def generate_run_cycle(num_frames=6):
    """Generates a fast 6-frame forward-leaning sprint cycle."""
    frames = generate_walk_cycle(num_frames=num_frames, stride_angle=0.58, arm_swing_amplitude=0.72)
    for idx, f in enumerate(frames):
        f["name"] = f"run_{idx:02d}"
        f["lean"] = 0.16
        f["bob"] *= 1.65
        f["elbow_l"] += 0.28
        f["elbow_r"] += 0.28
    return frames


def generate_dash_cycle():
    return [
        {"name": "dash_00", "squash": 0.90, "lean": 0.28, "thigh_l": 0.65, "shin_l": 0.85, "thigh_r": -0.50, "shin_r": 0.25, "arm_l": -0.55, "arm_r": -0.45, "elbow_l": 0.50, "elbow_r": 0.45, "bob": -0.04},
        {"name": "dash_01", "squash": 0.94, "lean": 0.34, "thigh_l": 0.75, "shin_l": 0.55, "thigh_r": -0.68, "shin_r": 0.35, "arm_l": -0.65, "arm_r": -0.55, "elbow_l": 0.40, "elbow_r": 0.40, "bob": 0.02},
        {"name": "dash_02", "squash": 1.01, "lean": 0.14, "thigh_l": 0.25, "shin_l": 0.30, "thigh_r": -0.20, "shin_r": 0.20, "arm_l": 0.15, "arm_r": -0.15, "elbow_l": 0.35, "elbow_r": 0.35, "bob": -0.01},
    ]


def generate_slash_cycle():
    """5-frame melee attack arc (`hand_r` windup -> strike -> follow-through)."""
    return [
        {"name": "slash_00", "lean": -0.08, "thigh_l": 0.22, "shin_l": 0.30, "thigh_r": -0.18, "arm_r": -0.75, "arm_down_r": 0.10, "elbow_r": 0.85, "arm_l": 0.25, "elbow_l": 0.40},
        {"name": "slash_01", "lean": -0.12, "thigh_l": 0.28, "shin_l": 0.35, "thigh_r": -0.22, "arm_r": -0.95, "arm_down_r": 0.05, "elbow_r": 0.95, "arm_l": 0.30, "elbow_l": 0.45},
        {"name": "slash_02", "squash": 0.96, "lean": 0.22, "thigh_l": 0.45, "shin_l": 0.50, "thigh_r": -0.35, "arm_r": 0.95, "arm_down_r": 0.22, "elbow_r": 0.12, "arm_l": -0.35, "elbow_l": 0.50, "bob": -0.03},
        {"name": "slash_03", "lean": 0.18, "thigh_l": 0.38, "shin_l": 0.42, "thigh_r": -0.30, "arm_r": 0.72, "arm_down_r": 0.32, "elbow_r": 0.25, "arm_l": -0.25, "elbow_l": 0.45},
        {"name": "slash_04", "lean": 0.06, "thigh_l": 0.15, "shin_l": 0.20, "thigh_r": -0.10, "arm_r": 0.25, "arm_down_r": 0.38, "elbow_r": 0.32, "arm_l": 0.05, "elbow_l": 0.30},
    ]


def generate_shoot_cycle():
    return [
        {"name": "shoot_00", "lean": 0.04, "arm_r": 0.78, "arm_down_r": 0.38, "elbow_r": 0.08, "arm_l": 0.55, "elbow_l": 0.45},
        {"name": "shoot_01", "squash": 0.98, "lean": -0.06, "arm_r": 0.92, "arm_down_r": 0.32, "elbow_r": 0.28, "arm_l": 0.48, "elbow_l": 0.52, "head_pitch": -0.06},
        {"name": "shoot_02", "lean": -0.03, "arm_r": 0.82, "arm_down_r": 0.36, "elbow_r": 0.16, "arm_l": 0.52, "elbow_l": 0.48},
        {"name": "shoot_03", "lean": 0.03, "arm_r": 0.76, "arm_down_r": 0.38, "elbow_r": 0.08, "arm_l": 0.55, "elbow_l": 0.45},
    ]


def generate_cast_cycle():
    return [
        {"name": "cast_00", "squash": 0.97, "bob": -0.02, "arm_l": 0.45, "arm_r": 0.45, "arm_down_l": 0.20, "arm_down_r": 0.20, "elbow_l": 0.65, "elbow_r": 0.65},
        {"name": "cast_01", "squash": 1.03, "bob": 0.03, "arm_l": 0.95, "arm_r": 0.95, "arm_down_l": -0.05, "arm_down_r": -0.05, "elbow_l": 0.25, "elbow_r": 0.25, "head_pitch": -0.14},
        {"name": "cast_02", "squash": 1.04, "bob": 0.05, "arm_l": 1.05, "arm_r": 1.05, "arm_down_l": -0.12, "arm_down_r": -0.12, "elbow_l": 0.15, "elbow_r": 0.15, "head_pitch": -0.18},
        {"name": "cast_03", "squash": 1.00, "bob": 0.00, "arm_l": 0.50, "arm_r": 0.50, "arm_down_l": 0.25, "arm_down_r": 0.25, "elbow_l": 0.45, "elbow_r": 0.45},
    ]


def generate_hurt_and_death():
    hurt = [
        {"name": "hurt_00", "squash": 0.94, "lean": -0.22, "bob": -0.02, "thigh_l": 0.25, "shin_l": 0.45, "arm_l": -0.35, "arm_r": -0.35, "head_pitch": -0.22},
        {"name": "hurt_01", "squash": 0.96, "lean": -0.28, "bob": -0.03, "thigh_l": 0.30, "shin_l": 0.50, "arm_l": -0.45, "arm_r": -0.40, "head_pitch": -0.26},
        {"name": "hurt_02", "squash": 0.99, "lean": -0.10, "bob": -0.01, "thigh_l": 0.12, "shin_l": 0.22, "arm_l": -0.10, "arm_r": -0.10, "head_pitch": -0.08},
    ]
    death = [
        {"name": "death_00", "squash": 0.95, "lean": -0.20, "bob": -0.03, "thigh_l": 0.30, "shin_l": 0.55, "thigh_r": 0.20, "shin_r": 0.45},
        {"name": "death_01", "squash": 0.88, "lean": -0.48, "bob": -0.12, "thigh_l": 0.55, "shin_l": 0.90, "thigh_r": 0.45, "shin_r": 0.80, "arm_l": -0.40, "arm_r": -0.40},
        {"name": "death_02", "squash": 0.78, "lean": -0.85, "bob": -0.26, "thigh_l": 0.65, "shin_l": 1.05, "thigh_r": 0.60, "shin_r": 0.95, "arm_l": -0.55, "arm_r": -0.55},
        {"name": "death_03", "squash": 0.68, "lean": -1.25, "bob": -0.38, "thigh_l": 0.35, "shin_l": 0.45, "thigh_r": 0.30, "shin_r": 0.40, "arm_l": -0.20, "arm_r": -0.20},
    ]
    return hurt, death


def get_animation_catalog():
    """Full procedural animation catalog selectable via `--animations`."""
    hurt, death = generate_hurt_and_death()
    return {
        "walk": generate_walk_cycle(num_frames=6, stride_angle=0.36, arm_swing_amplitude=0.45),
        "idle": generate_idle_cycle(num_frames=4),
        "action": [
            {
                "name": "jump",
                "squash": 1.03,
                "thigh_l": 0.55,
                "shin_l": 0.75,
                "thigh_r": -0.20,
                "shin_r": 0.25,
                "arm_down_l": 0.18,
                "arm_down_r": 0.18,
                "arm_l": 0.45,
                "arm_r": 0.35,
                "elbow_l": 0.65,
                "elbow_r": 0.55,
                "bob": 0.05,
                "lean": -0.03,
                "head_pitch": -0.14,
            },
            {
                "name": "fall",
                "squash": 0.98,
                "thigh_l": 0.35,
                "shin_l": 0.65,
                "thigh_r": 0.15,
                "shin_r": 0.55,
                "arm_down_l": 0.05,
                "arm_down_r": 0.05,
                "arm_l": -0.30,
                "arm_r": -0.20,
                "elbow_l": 0.45,
                "elbow_r": 0.40,
                "bob": -0.01,
                "lean": 0.08,
                "head_pitch": 0.16,
            },
        ],
        "run": generate_run_cycle(num_frames=6),
        "dash": generate_dash_cycle(),
        "slash": generate_slash_cycle(),
        "shoot": generate_shoot_cycle(),
        "cast": generate_cast_cycle(),
        "hurt": hurt,
        "death": death,
    }


def get_default_animations():
    cat = get_animation_catalog()
    return {k: cat[k] for k in ("walk", "idle", "action")}


def resolve_animations(anim_csv: str, custom_poses_path=None):
    cat = get_animation_catalog()
    if custom_poses_path is not None and Path(custom_poses_path).is_file():
        custom_data = json.loads(Path(custom_poses_path).read_text(encoding="utf-8"))
        if isinstance(custom_data, dict):
            cat.update(custom_data)

    requested = [tok.strip().lower() for tok in anim_csv.split(",") if tok.strip()]
    selected = {}
    for key in requested:
        if key in cat:
            selected[key] = cat[key]
    if not selected:
        selected = get_default_animations()
    return selected


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def import_and_prepare_mesh(model_path: Path):
    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=str(model_path))

    meshes = [obj for obj in scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh found in {model_path}")

    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()

    char_obj = bpy.context.active_object
    char_obj.name = "Character_Mesh"
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    bpy.context.view_layer.update()
    world_verts = [char_obj.matrix_world @ v.co for v in char_obj.data.vertices]

    bounds = {
        "min_x": min(v.x for v in world_verts),
        "max_x": max(v.x for v in world_verts),
        "min_y": min(v.y for v in world_verts),
        "max_y": max(v.y for v in world_verts),
        "min_z": min(v.z for v in world_verts),
        "max_z": max(v.z for v in world_verts),
    }
    bounds["height"] = max(1e-4, bounds["max_z"] - bounds["min_z"])
    bounds["wingspan"] = max(1e-4, bounds["max_x"] - bounds["min_x"])
    bounds["center_x"] = (bounds["min_x"] + bounds["max_x"]) / 2.0
    bounds["center_y"] = (bounds["min_y"] + bounds["max_y"]) / 2.0
    bounds["center_z"] = (bounds["min_z"] + bounds["max_z"]) / 2.0

    return char_obj, bounds


def assign_robust_distance_weights(char_obj, armature_obj, b, falloff_scale=0.065):
    """Fail-safe capsule weight assignment with anatomical height & width guards."""
    mesh = char_obj.data
    num_verts = len(mesh.vertices)
    verts = np.empty((num_verts, 3), dtype=np.float64)
    mesh.vertices.foreach_get("co", verts.ravel())

    mat_world = np.array(char_obj.matrix_world, dtype=np.float64)
    verts_w = (verts @ mat_world[:3, :3].T) + mat_world[:3, 3]

    bones = armature_obj.data.bones
    bone_names = [bone.name for bone in bones]
    num_bones = len(bones)

    char_obj.vertex_groups.clear()
    vgroups = {name: char_obj.vertex_groups.new(name=name) for name in bone_names}

    arm_mat = armature_obj.matrix_world
    dist_sq_matrix = np.zeros((num_verts, num_bones), dtype=np.float64)

    cx = b["center_x"]
    min_z = b["min_z"]
    h = b["height"]
    w = b["wingspan"]
    leg_x = w * 0.11
    shoulder_x = w * 0.18

    vx = verts_w[:, 0] - cx
    vz = verts_w[:, 2]

    for b_idx, bone in enumerate(bones):
        head = np.array(arm_mat @ bone.head_local, dtype=np.float64)
        tail = np.array(arm_mat @ bone.tail_local, dtype=np.float64)
        ab = tail - head
        ab_len_sq = np.dot(ab, ab)

        if ab_len_sq < 1e-8:
            diff = verts_w - head
        else:
            t = np.clip(np.dot(verts_w - head, ab) / ab_len_sq, 0.0, 1.0)
            closest = head[None, :] + t[:, None] * ab[None, :]
            diff = verts_w - closest

        d2 = np.sum(diff * diff, axis=1)
        bname = bone.name

        if bname.endswith("_L"):
            d2 = np.where(vx < leg_x * 0.25, d2 + 10.0, d2)
        elif bname.endswith("_R"):
            d2 = np.where(vx > -leg_x * 0.25, d2 + 10.0, d2)

        if "Thigh" in bname or "Shin" in bname:
            in_cloth_strip = (np.abs(vx) < leg_x * 0.55) & (vz > min_z + h * 0.16)
            in_hand_zone = (np.abs(vx) > w * 0.25) & (vz > min_z + h * 0.24)
            d2 = np.where(in_cloth_strip | in_hand_zone, d2 + 6.0, d2)

        if bname in ("Pelvis", "Root"):
            in_arm_or_boot = ((np.abs(vx) > w * 0.22) & (vz > min_z + h * 0.24)) | (
                vz < min_z + h * 0.16
            )
            d2 = np.where(in_arm_or_boot, d2 + 6.0, d2)

        if "UpperArm" in bname:
            in_excluded = (
                ((np.abs(vx) < shoulder_x * 0.90) & (vz > min_z + h * 0.50))
                | (vz > min_z + h * 0.75)
                | (vz < min_z + h * 0.45)
            )
            d2 = np.where(in_excluded, d2 + 6.0, d2)
        elif "Forearm" in bname:
            in_excluded = (
                (np.abs(vx) < w * 0.21)
                | (vz > min_z + h * 0.62)
                | (vz < min_z + h * 0.24)
            )
            d2 = np.where(in_excluded, d2 + 6.0, d2)

        if bname == "Head":
            d2 = np.where(vz < min_z + h * 0.75, d2 + 6.0, d2)

        dist_sq_matrix[:, b_idx] = d2

    sigma = max(1e-4, falloff_scale)
    raw_weights = 1.0 / ((dist_sq_matrix / (sigma**2)) ** 2 + 1e-6)

    top_k = 2
    partition_idx = np.argpartition(raw_weights, -top_k, axis=1)[:, -top_k:]
    filtered_weights = np.zeros_like(raw_weights)
    rows = np.arange(num_verts)[:, None]
    filtered_weights[rows, partition_idx] = raw_weights[rows, partition_idx]

    row_sums = filtered_weights.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    norm_weights = filtered_weights / row_sums

    for b_idx, name in enumerate(bone_names):
        vg = vgroups[name]
        w_col = norm_weights[:, b_idx]
        nonzero_indices = np.where(w_col > 1e-3)[0]
        for v_idx in nonzero_indices:
            vg.add([int(v_idx)], float(w_col[v_idx]), "REPLACE")


def build_rig_and_bind(scene, char_obj, b):
    armature_data = bpy.data.armatures.new("CharArmature")
    armature_obj = bpy.data.objects.new("CharArmature", armature_data)
    scene.collection.objects.link(armature_obj)
    bpy.context.view_layer.objects.active = armature_obj

    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = armature_data.edit_bones

    root = edit_bones.new("Root")
    root.head = (b["center_x"], b["center_y"], b["min_z"] + b["height"] * 0.48)
    root.tail = (b["center_x"], b["center_y"], b["min_z"] + b["height"] * 0.75)

    pelvis = edit_bones.new("Pelvis")
    pelvis.head = (b["center_x"], b["center_y"], b["min_z"] + b["height"] * 0.48)
    pelvis.tail = (b["center_x"], b["center_y"], b["min_z"] + b["height"] * 0.20)
    pelvis.parent = root

    head = edit_bones.new("Head")
    head.head = root.tail
    head.tail = (b["center_x"], b["center_y"], b["max_z"])
    head.parent = root

    leg_x = b["wingspan"] * 0.11
    for suffix, sign in [("L", 1.0), ("R", -1.0)]:
        hx = b["center_x"] + (sign * leg_x)
        thigh = edit_bones.new(f"Thigh_{suffix}")
        thigh.head = (hx, b["center_y"], b["min_z"] + b["height"] * 0.48)
        thigh.tail = (hx, b["center_y"], b["min_z"] + b["height"] * 0.26)
        thigh.parent = root

        shin = edit_bones.new(f"Shin_{suffix}")
        shin.head = thigh.tail
        shin.tail = (hx, b["center_y"], b["min_z"])
        shin.parent = thigh

    shoulder_x = b["wingspan"] * 0.18
    elbow_x = b["wingspan"] * 0.30
    hand_x = b["wingspan"] * 0.48

    shoulder_z = b["min_z"] + b["height"] * 0.72
    elbow_z = b["min_z"] + b["height"] * 0.585
    hand_z = b["min_z"] + b["height"] * 0.28

    for suffix, sign in [("L", 1.0), ("R", -1.0)]:
        u_arm = edit_bones.new(f"UpperArm_{suffix}")
        u_arm.head = (b["center_x"] + (sign * shoulder_x), b["center_y"], shoulder_z)
        u_arm.tail = (b["center_x"] + (sign * elbow_x), b["center_y"], elbow_z)
        u_arm.parent = root

        f_arm = edit_bones.new(f"Forearm_{suffix}")
        f_arm.head = u_arm.tail
        f_arm.tail = (b["center_x"] + (sign * hand_x), b["center_y"], hand_z)
        f_arm.parent = u_arm

    bpy.ops.armature.select_all(action="SELECT")
    bpy.ops.armature.calculate_roll(type="GLOBAL_POS_Y")
    bpy.ops.object.mode_set(mode="OBJECT")

    char_obj.modifiers.clear()
    char_obj.parent = armature_obj
    arm_mod = char_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = armature_obj
    arm_mod.use_deform_preserve_volume = True

    assign_robust_distance_weights(
        char_obj,
        armature_obj,
        b,
        falloff_scale=b["height"] * 0.055,
    )
    return armature_obj


def set_bone_world_rotation(pose_bone, posed_matrices, euler_world, translation_world=None):
    M_rest = pose_bone.bone.matrix_local
    if pose_bone.parent is not None:
        M_parent_rest = pose_bone.parent.bone.matrix_local
        M_parent_posed = posed_matrices[pose_bone.parent.name]
        M_default_posed = M_parent_posed @ M_parent_rest.inverted() @ M_rest
    else:
        M_default_posed = M_rest.copy()

    head_pos = M_default_posed.to_translation()
    R_world = euler_world.to_matrix().to_4x4()

    M_target_posed = (
        Matrix.Translation(head_pos)
        @ R_world
        @ Matrix.Translation(-head_pos)
        @ M_default_posed
    )

    if translation_world is not None:
        M_target_posed.translation += Vector(translation_world)

    pose_bone.matrix_basis = M_default_posed.inverted() @ M_target_posed
    posed_matrices[pose_bone.name] = M_target_posed


def apply_pose(armature_obj, pose, bounds):
    min_z = bounds["min_z"]
    height = bounds["height"]
    squash = pose.get("squash", 1.0)
    bulge = 1.0 + (1.0 - squash) * 0.35

    armature_obj.scale = (1.0, bulge, squash)
    armature_obj.location = (0.0, 0.0, min_z * (1.0 - squash))

    pose_bones = armature_obj.pose.bones
    for pb in pose_bones:
        pb.matrix_basis.identity()

    posed_matrices = {}

    lean = pose.get("lean", 0.0)
    bob_z = pose.get("bob", 0.0) * height
    set_bone_world_rotation(
        pose_bones["Root"],
        posed_matrices,
        Euler((-lean, 0.0, 0.0), "XYZ"),
        translation_world=(0.0, 0.0, bob_z),
    )

    head_pitch = pose.get("head_pitch", 0.0)
    set_bone_world_rotation(
        pose_bones["Head"],
        posed_matrices,
        Euler((-head_pitch, 0.0, 0.0), "XYZ"),
    )

    thigh_l = pose.get("thigh_l", 0.0)
    thigh_r = pose.get("thigh_r", 0.0)
    shin_l = max(0.0, pose.get("shin_l", 0.0))
    shin_r = max(0.0, pose.get("shin_r", 0.0))

    set_bone_world_rotation(pose_bones["Thigh_L"], posed_matrices, Euler((-thigh_l, 0.0, 0.0), "XYZ"))
    set_bone_world_rotation(pose_bones["Thigh_R"], posed_matrices, Euler((-thigh_r, 0.0, 0.0), "XYZ"))
    set_bone_world_rotation(pose_bones["Shin_L"], posed_matrices, Euler((shin_l, 0.0, 0.0), "XYZ"))
    set_bone_world_rotation(pose_bones["Shin_R"], posed_matrices, Euler((shin_r, 0.0, 0.0), "XYZ"))

    avg_thigh = 0.25 * (thigh_l + thigh_r)
    set_bone_world_rotation(pose_bones["Pelvis"], posed_matrices, Euler((-avg_thigh, 0.0, 0.0), "XYZ"))

    for suffix, side_sign in [("L", 1.0), ("R", -1.0)]:
        swing = pose.get(f"arm_{suffix.lower()}", 0.0)
        elbow = max(0.0, pose.get(f"elbow_{suffix.lower()}", 0.0))
        arm_down = pose.get(f"arm_down_{suffix.lower()}", BASE_ARM_ADDUCTION)

        u_pb = pose_bones[f"UpperArm_{suffix}"]
        u_euler = Euler((-swing, side_sign * arm_down, 0.0), "YXZ")
        set_bone_world_rotation(u_pb, posed_matrices, u_euler)

        f_pb = pose_bones[f"Forearm_{suffix}"]
        f_euler = Euler((-(swing + elbow), side_sign * arm_down, 0.0), "YXZ")
        set_bone_world_rotation(f_pb, posed_matrices, f_euler)


def camera_angles_for_mode(camera_mode: str, view_side: str):
    """Returns ordered `(suffix_or_empty, yaw_deg, elevation_deg)` tuples."""
    mode = (camera_mode or "side").lower()
    if mode == "topdown4":
        # Front in Blender character space is -Y (yaw = -90 looks from -Y toward +Y)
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
    # Default 2D side-scroller lateral orthographic view
    if view_side == "RIGHT":
        return [("", 0.0, 0.0)]
    return [("", 180.0, 0.0)]


def aim_camera_and_lights(cam_obj, lights, bounds, yaw_deg: float, elev_deg: float, cam_dist=15.0):
    target = Vector((bounds["center_x"], bounds["center_y"], bounds["center_z"]))
    yaw = math.radians(yaw_deg)
    elev = math.radians(elev_deg)
    horiz = cam_dist * math.cos(elev)
    offset = Vector((horiz * math.cos(yaw), horiz * math.sin(yaw), cam_dist * math.sin(elev)))
    cam_obj.location = target + offset
    cam_obj.rotation_euler = (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()

    key_yaw = yaw - math.radians(28.0)
    fill_yaw = yaw + math.radians(42.0)
    rim_yaw = yaw + math.radians(155.0)
    for lobj, lyaw, lelev in [
        (lights[0], key_yaw, elev + math.radians(22.0)),
        (lights[1], fill_yaw, elev - math.radians(8.0)),
        (lights[2], rim_yaw, math.radians(38.0)),
    ]:
        loff = Vector((
            10.0 * math.cos(lelev) * math.cos(lyaw),
            10.0 * math.cos(lelev) * math.sin(lyaw),
            10.0 * math.sin(lelev),
        ))
        lobj.location = target + loff
        lobj.rotation_euler = (target - lobj.location).to_track_quat("-Z", "Y").to_euler()


def setup_camera_and_lights(scene, bounds, view_side="LEFT", padding_factor=1.35):
    span = max(bounds["height"], bounds["wingspan"])
    ortho_height = span * padding_factor
    cam_data = bpy.data.cameras.new("SideCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho_height

    cam_obj = bpy.data.objects.new("SideCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    def add_sun(name, energy, angle=15.0):
        ldata = bpy.data.lights.new(name=name, type="SUN")
        ldata.energy = energy
        ldata.angle = math.radians(angle)
        ldata.use_shadow = False
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        scene.collection.objects.link(lobj)
        return lobj

    lights = [
        add_sun("KeyLight", 3.5, angle=20.0),
        add_sun("FillLight", 1.5, angle=45.0),
        add_sun("RimLight", 1.2, angle=15.0),
    ]
    init_yaw = 0.0 if view_side == "RIGHT" else 180.0
    aim_camera_and_lights(cam_obj, lights, bounds, init_yaw, 0.0)

    world = bpy.data.worlds.new("SpriteWorld")
    scene.world = world
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs[0].default_value = (1.0, 0.98, 0.95, 1.0)
        bg_node.inputs[1].default_value = 0.65

    return cam_obj, lights


def apply_cel_shading(char_obj):
    """Wraps existing mesh materials in a 3-band quantized toon ramp if ShaderToRGB is supported."""
    for slot in char_obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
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
            # Graceful fallback across headless GPU drivers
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


def compute_frame_sockets(scene, cam_obj, armature_obj):
    """Projects key attachment bone positions into normalized `[u, v]` (`0..1` top-left origin)."""
    pb = armature_obj.pose.bones
    mw = armature_obj.matrix_world
    socket_targets = {}
    if "Forearm_R" in pb:
        socket_targets["hand_r"] = mw @ pb["Forearm_R"].tail
    if "Forearm_L" in pb:
        socket_targets["hand_l"] = mw @ pb["Forearm_L"].tail
    if "Head" in pb:
        socket_targets["head"] = mw @ pb["Head"].tail
    if "Root" in pb:
        socket_targets["back"] = mw @ ((pb["Root"].head + pb["Root"].tail) * 0.5)

    projected = {}
    for name, world_pt in socket_targets.items():
        co_2d = world_to_camera_view(scene, cam_obj, world_pt)
        u = float(min(1.0, max(0.0, co_2d.x)))
        v = float(min(1.0, max(0.0, 1.0 - co_2d.y)))
        projected[name] = [round(u, 4), round(v, 4)]
    return projected


def select_eevee_engine() -> str:
    available = {
        item.identifier
        for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    }
    if "BLENDER_EEVEE_NEXT" in available:
        return "BLENDER_EEVEE_NEXT"
    return "BLENDER_EEVEE"


def render_frames(
    scene,
    cam_obj,
    lights,
    armature_obj,
    bounds,
    animations,
    angles,
    output_dir: Path,
    render_res=(256, 256),
    file_prefix="",
):
    scene.render.engine = select_eevee_engine()
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = render_res
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    output_dir.mkdir(parents=True, exist_ok=True)
    rendered_grid = []
    expanded_rows_meta = []

    total_frames = sum(len(frames) for frames in animations.values()) * len(angles)
    done_frames = 0

    for anim_name, frames in animations.items():
        for dir_suffix, yaw_deg, elev_deg in angles:
            aim_camera_and_lights(cam_obj, lights, bounds, yaw_deg, elev_deg)
            row_name = f"{anim_name}_{dir_suffix}" if dir_suffix else anim_name
            row_files = []
            row_frame_names = []
            row_sockets = []

            for idx, pose in enumerate(frames):
                base_id = pose.get("name", f"{anim_name}_{idx:02d}")
                frame_id = f"{base_id}_{dir_suffix}" if dir_suffix else base_id
                apply_pose(armature_obj, pose, bounds)
                bpy.context.view_layer.update()

                row_sockets.append(compute_frame_sockets(scene, cam_obj, armature_obj))
                row_frame_names.append(frame_id)

                frame_path = output_dir / f"{file_prefix}{frame_id}.png"
                scene.render.filepath = str(frame_path)
                bpy.ops.render.render(write_still=True)
                row_files.append(frame_path)

                done_frames += 1
                print(
                    "[PROGRESS] "
                    + json.dumps({
                        "label": f"Rendering {file_prefix}{frame_id}",
                        "current": done_frames,
                        "total": total_frames,
                    }),
                    flush=True,
                )
                print(
                    f"[STAGE] Rendered frame {done_frames}/{total_frames}: {file_prefix}{frame_id}.png",
                    flush=True,
                )

            rendered_grid.append(row_files)
            expanded_rows_meta.append({
                "name": row_name,
                "frame_count": len(row_frame_names),
                "frames": row_frame_names,
                "sockets": row_sockets,
            })

    return rendered_grid, expanded_rows_meta


def pack_spritesheet(rendered_grid, spritesheet_path: Path, render_res=(256, 256)):
    fw, fh = render_res
    num_rows = len(rendered_grid)
    max_cols = max(len(row) for row in rendered_grid)
    sheet_w = max_cols * fw
    sheet_h = num_rows * fh

    sheet_pixels = np.zeros((sheet_h, sheet_w, 4), dtype=np.float32)

    for row_idx, row_files in enumerate(rendered_grid):
        inv_row = (num_rows - 1) - row_idx
        y_start = inv_row * fh
        for col_idx, file_path in enumerate(row_files):
            if file_path.exists():
                img = bpy.data.images.load(str(file_path))
                px = np.array(img.pixels[:], dtype=np.float32).reshape((fh, fw, 4))
                x_start = col_idx * fw
                sheet_pixels[y_start : y_start + fh, x_start : x_start + fw, :] = px
                bpy.data.images.remove(img)

    spritesheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet_img = bpy.data.images.new("Spritesheet", width=sheet_w, height=sheet_h, alpha=True)
    sheet_img.pixels = sheet_pixels.flatten()
    sheet_img.filepath_raw = str(spritesheet_path)
    sheet_img.file_format = "PNG"
    sheet_img.save()
    print(f"[OUTPUT] {spritesheet_path.resolve()}", flush=True)


def write_spritesheet_metadata(rows_meta: list, meta_path: Path, frame_size: int, camera_mode="side"):
    max_cols = max((r["frame_count"] for r in rows_meta), default=1)
    payload = {
        "frame_width": frame_size,
        "frame_height": frame_size,
        "columns": max_cols,
        "camera_mode": camera_mode,
        "rows": rows_meta,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[META] {meta_path.resolve()}", flush=True)


def parse_arguments():
    raw_args = sys.argv
    if "--" in raw_args:
        script_args = raw_args[raw_args.index("--") + 1 :]
    else:
        script_args = []

    parser = argparse.ArgumentParser(
        prog="blender -b -P scripts/blender_3d_to_spritesheet.py --",
        description="Auto-rig an A-pose humanoid .glb mesh and render an orthographic 2D RGBA spritesheet.",
    )
    parser.add_argument("model", type=Path, help="Input .glb / .gltf character mesh path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output packed spritesheet PNG path (default: <stem>_spritesheet.png).",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=None,
        help="Directory for individual rendered PNG frames (default: <stem>_frames/).",
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Output JSON metadata path (default: <output_dir>/spritesheet_meta.json).",
    )
    parser.add_argument(
        "--view-side",
        choices=["LEFT", "RIGHT"],
        default="LEFT",
        help="Orthographic side camera orientation (default: LEFT).",
    )
    parser.add_argument(
        "--frame-size",
        type=int,
        default=256,
        help="Square pixel resolution per frame (default: 256).",
    )
    parser.add_argument(
        "--export-rigged-glb",
        type=Path,
        default=None,
        help="Optional path to export the skinned CharArmature + NLA animation clips as a .glb.",
    )
    parser.add_argument(
        "--animations",
        default="walk,idle,action",
        help="Comma-separated animation rows to bake (walk,idle,action,run,dash,slash,shoot,cast,hurt,death).",
    )
    parser.add_argument(
        "--custom-poses",
        type=Path,
        default=None,
        help="Optional JSON file mapping custom animation names to pose dictionaries.",
    )
    parser.add_argument(
        "--camera-mode",
        choices=["side", "topdown4", "iso4", "iso8"],
        default="side",
        help="Camera projection mode: side (2-way), topdown4 (RPG 4-dir), iso4, or iso8.",
    )
    parser.add_argument(
        "--cel-shade",
        action="store_true",
        help="Apply quantized toon/cel shading bands to character materials.",
    )
    parser.add_argument(
        "--emit-normals",
        type=Path,
        default=None,
        help="Optional output path for a matching camera-space 2D normal-map spritesheet PNG.",
    )
    args = parser.parse_args(script_args)

    if not args.model.exists():
        print(f"Error: Model not found at '{args.model}'", file=sys.stderr, flush=True)
        sys.exit(1)

    return args


def export_rigged_animated_glb(scene, armature_obj, bounds, animations: dict, out_glb: Path):
    """Bakes each animation row as a keyframed Action / NLA track on `armature_obj` and exports `.glb`."""
    if armature_obj.animation_data is None:
        armature_obj.animation_data_create()

    for anim_name, frames in animations.items():
        action = bpy.data.actions.new(name=anim_name)
        armature_obj.animation_data.action = action
        for idx, pose in enumerate(frames):
            frame_num = idx * 3 + 1
            scene.frame_set(frame_num)
            apply_pose(armature_obj, pose, bounds)
            armature_obj.keyframe_insert(data_path="location", frame=frame_num)
            armature_obj.keyframe_insert(data_path="scale", frame=frame_num)
            for pb in armature_obj.pose.bones:
                pb.keyframe_insert(data_path="location", frame=frame_num)
                pb.keyframe_insert(data_path="rotation_quaternion", frame=frame_num)
                pb.keyframe_insert(data_path="rotation_euler", frame=frame_num)

        track = armature_obj.animation_data.nla_tracks.new()
        track.name = anim_name
        track.strips.new(anim_name, 1, action)

    armature_obj.animation_data.action = None
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        export_animations=True,
        export_skins=True,
    )
    print(f"[RIGGED_GLB] {out_glb.resolve()}", flush=True)


def main():
    args = parse_arguments()
    model_path: Path = args.model
    frames_dir = args.frames_dir or (model_path.parent / f"{model_path.stem}_frames")
    spritesheet_path = args.output or (model_path.parent / f"{model_path.stem}_spritesheet.png")
    meta_path = args.meta or (spritesheet_path.parent / "spritesheet_meta.json")
    frame_res = (args.frame_size, args.frame_size)

    print(f"[STAGE] Importing 3D model: {model_path.resolve()}", flush=True)
    scene = reset_scene()
    char_obj, bounds = import_and_prepare_mesh(model_path)

    print("[STAGE] Building procedural humanoid rig & anatomical capsule weights...", flush=True)
    armature_obj = build_rig_and_bind(scene, char_obj, bounds)
    if args.cel_shade:
        apply_cel_shading(char_obj)

    cam_obj, lights = setup_camera_and_lights(scene, bounds, view_side=args.view_side)
    angles = camera_angles_for_mode(args.camera_mode, args.view_side)
    animations = resolve_animations(args.animations, args.custom_poses)

    rendered_grid, rows_meta = render_frames(
        scene,
        cam_obj,
        lights,
        armature_obj,
        bounds,
        animations,
        angles,
        frames_dir,
        render_res=frame_res,
    )

    if args.export_rigged_glb is not None:
        export_rigged_animated_glb(scene, armature_obj, bounds, animations, args.export_rigged_glb)

    print("[STAGE] Packing spritesheet PNG & writing metadata...", flush=True)
    pack_spritesheet(rendered_grid, spritesheet_path, render_res=frame_res)

    if args.emit_normals is not None:
        print("[STAGE] Rendering matching 2D camera-space normal map spritesheet...", flush=True)
        orig_mats = [slot.material for slot in char_obj.material_slots]
        normal_mat = build_camera_space_normal_material()
        if not char_obj.material_slots:
            char_obj.data.materials.append(normal_mat)
        else:
            for slot in char_obj.material_slots:
                slot.material = normal_mat
        normal_frames_dir = frames_dir / "_normals"
        normal_grid, _ = render_frames(
            scene,
            cam_obj,
            lights,
            armature_obj,
            bounds,
            animations,
            angles,
            normal_frames_dir,
            render_res=frame_res,
            file_prefix="norm_",
        )
        pack_spritesheet(normal_grid, args.emit_normals, render_res=frame_res)
        print(f"[NORMAL_OUTPUT] {args.emit_normals.resolve()}", flush=True)
        for idx, mat in enumerate(orig_mats):
            if idx < len(char_obj.material_slots):
                char_obj.material_slots[idx].material = mat

    write_spritesheet_metadata(rows_meta, meta_path, args.frame_size, camera_mode=args.camera_mode)


if __name__ == "__main__":
    main()
