#!/usr/bin/env python3
"""Stage 3: Headless Blender procedural A-pose humanoid auto-rigging & RGBA spritesheet baker.

Usage:
  blender -b -P scripts/blender_3d_to_spritesheet.py -- <model.glb> [options]
"""

import argparse
from collections import deque
import heapq
import json
import math
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

try:
    import bmesh
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector, Euler, Matrix
except ImportError:
    bmesh = None
    bpy = None
    world_to_camera_view = None
    Vector = Euler = Matrix = None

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


def _smooth_pos(x: float) -> float:
    return x if x > 0.0 else 0.0


def _find_underarm_split_x(canon_pos, canon_part, cx: float, min_z: float, body_h: float, w: float, side_sign: float) -> float:
    """Locates the horizontal underarm gap separating the torso/waist from a hanging A-pose arm."""
    z0 = min_z + 0.50 * body_h
    z1 = min_z + 0.65 * body_h
    xs = sorted(
        (canon_pos[u][0] - cx) * side_sign
        for u in range(len(canon_pos))
        if canon_part[u] == 1 and z0 <= canon_pos[u][2] <= z1 and (canon_pos[u][0] - cx) * side_sign > 0.05 * w
    )
    if len(xs) >= 10:
        best_gap = 0.0
        best_mid = w * 0.24
        for i in range(len(xs) - 1):
            if xs[i] > 0.12 * w and xs[i + 1] < 0.44 * w:
                gap = xs[i + 1] - xs[i]
                if gap > best_gap:
                    best_gap = gap
                    best_mid = 0.5 * (xs[i] + xs[i + 1])
        if best_gap > 0.015 * w:
            return best_mid
    return w * 0.24


def analyze_humanoid_topology(verts_w, tris, b):
    """Analyzes welded 3D surface topology and cross-section silhouettes to:
    1. Measure true head crown height (`body_h`), ignoring thin helmet antennas/plumes/horns.
    2. Topologically separate `BODY_OR_LEG` (1) from `FREE_ARM_L` (2) and `FREE_ARM_R` (3) below
       the armpit so wide thighs, knee pads, boots, or hip pouches NEVER bleed onto `Forearm`.
    3. Flag tiny floating marching-cubes crumbs (`-1`) and accidental Stage-2 hand-to-thigh bridges.
    4. Detect separated Left (`1`) vs. Right (`2`) leg islands below the groin so inner thighs do
       not bind to stationary `Pelvis`.
    5. Compute adaptive 11-bone `CharArmature` joint coordinates tailored to the mesh's anatomy.
    """
    n = len(verts_w)
    cx, cy = b["center_x"], b["center_y"]
    min_z, max_z = b["min_z"], b["max_z"]
    raw_h = max(1e-4, b["height"])
    w = max(1e-4, b["wingspan"])

    # 1. Crown-of-head Z-profile (prevents thin helmet antennas/horns from skewing shoulder/hip heights)
    num_bins = 50
    bin_spans = [0.0] * num_bins
    bin_xs = [[] for _ in range(num_bins)]
    for vx, _vy, vz in verts_w:
        bi = min(num_bins - 1, max(0, int(((vz - min_z) / raw_h) * num_bins)))
        bin_xs[bi].append(vx - cx)
    for bi in range(num_bins):
        if len(bin_xs[bi]) >= 6:
            s = sorted(bin_xs[bi])
            lo = s[max(0, int(0.03 * (len(s) - 1)))]
            hi = s[min(len(s) - 1, int(0.97 * (len(s) - 1)))]
            bin_spans[bi] = hi - lo

    torso_spans = [bin_spans[bi] for bi in range(22, 38) if bin_spans[bi] > 0.0]
    ref_torso_span = sorted(torso_spans)[len(torso_spans) // 2] if torso_spans else w * 0.45
    top_head_bin = num_bins - 1
    for bi in range(num_bins - 1, int(num_bins * 0.78), -1):
        if bin_spans[bi] >= ref_torso_span * 0.22:
            top_head_bin = bi
            break
    body_max_z = max(
        min_z + raw_h * 0.82,
        min(max_z, min_z + raw_h * min(1.0, (top_head_bin + 1.0) / num_bins)),
    )
    body_h = max(1e-4, body_max_z - min_z)

    # 2. Weld coincident 3D vertices (stitches glTF UV/material seams into a unified surface graph)
    inv_cell = 10000.0 / body_h
    pos_to_canon = {}
    v_to_canon = [0] * n
    canon_pos = []
    for i, (vx, vy, vz) in enumerate(verts_w):
        key = (round(vx * inv_cell), round(vy * inv_cell), round(vz * inv_cell))
        c = pos_to_canon.get(key)
        if c is None:
            c = len(canon_pos)
            pos_to_canon[key] = c
            canon_pos.append((vx, vy, vz))
        v_to_canon[i] = c

    m = len(canon_pos)
    adj_sets = [set() for _ in range(m)]
    for i0, i1, i2 in tris:
        c0, c1, c2 = v_to_canon[i0], v_to_canon[i1], v_to_canon[i2]
        if c0 != c1:
            adj_sets[c0].add(c1)
            adj_sets[c1].add(c0)
        if c1 != c2:
            adj_sets[c1].add(c2)
            adj_sets[c2].add(c1)
        if c2 != c0:
            adj_sets[c2].add(c0)
            adj_sets[c0].add(c2)
    adj = [list(s) for s in adj_sets]

    # 3. Sub-armpit connected-island classification (`z < armpit_z`)
    armpit_z = min_z + body_h * 0.66
    canon_part = [0] * m
    vis = [False] * m
    for u in range(m):
        if canon_pos[u][2] >= armpit_z or vis[u]:
            continue
        q = deque([u])
        vis[u] = True
        comp = []
        c_min_z = c_max_z = canon_pos[u][2]
        c_min_ax = abs(canon_pos[u][0] - cx)
        c_sum_vx = 0.0
        while q:
            cur = q.popleft()
            comp.append(cur)
            px, _py, pz = canon_pos[cur]
            if pz < c_min_z:
                c_min_z = pz
            if pz > c_max_z:
                c_max_z = pz
            ax = abs(px - cx)
            if ax < c_min_ax:
                c_min_ax = ax
            c_sum_vx += px - cx
            for nb in adj[cur]:
                if canon_pos[nb][2] < armpit_z and not vis[nb]:
                    vis[nb] = True
                    q.append(nb)

        if (
            m >= 2000
            and len(comp) < max(12, int(0.0015 * m))
            and (c_max_z - c_min_z) < 0.05 * body_h
            and c_min_z > min_z + 0.02 * body_h
        ):
            tag = -1  # Tiny disconnected marching-cubes floater crumb
        elif c_min_z < min_z + 0.20 * body_h or c_min_ax < 0.14 * w:
            tag = 1  # Central torso / pelvis / legs
        else:
            tag = 2 if (c_sum_vx / len(comp)) >= 0.0 else 3  # Free Left or Right arm

        for k in comp:
            canon_part[k] = tag

    # 3b. Euclidean-Dijkstra Voronoi fallback if Stage 2 fused a fingertip onto the outer thigh/hip
    min_arm_verts = max(3, int(0.002 * m))
    has_l_arm = sum(1 for p in canon_part if p == 2) >= min_arm_verts
    has_r_arm = sum(1 for p in canon_part if p == 3) >= min_arm_verts
    if m >= 64 and (not has_l_arm or not has_r_arm):
        split_l = _find_underarm_split_x(canon_pos, canon_part, cx, min_z, body_h, w, +1.0)
        split_r = _find_underarm_split_x(canon_pos, canon_part, cx, min_z, body_h, w, -1.0)
        pq = []
        best_dist = [1e30] * m
        geo_tag = [0] * m
        core_half_x = min(split_l, split_r) * 0.88
        for u in range(m):
            if canon_part[u] != 1:
                continue
            vx = canon_pos[u][0] - cx
            pz = canon_pos[u][2]
            if pz < min_z + 0.24 * body_h or abs(vx) < core_half_x:
                geo_tag[u] = 1
                best_dist[u] = 0.0
                heapq.heappush(pq, (0.0, u))
            elif not has_l_arm and (
                (pz >= armpit_z - 0.06 * body_h and vx > split_l)
                or (pz >= min_z + 0.24 * body_h and vx > 0.43 * w)
            ):
                geo_tag[u] = 2
                best_dist[u] = 0.0
                heapq.heappush(pq, (0.0, u))
            elif not has_r_arm and (
                (pz >= armpit_z - 0.06 * body_h and vx < -split_r)
                or (pz >= min_z + 0.24 * body_h and vx < -0.43 * w)
            ):
                geo_tag[u] = 3
                best_dist[u] = 0.0
                heapq.heappush(pq, (0.0, u))

        if any(t in (2, 3) for t in geo_tag):
            while pq:
                d_cur, cur = heapq.heappop(pq)
                if d_cur > best_dist[cur] + 1e-9:
                    continue
                ct = geo_tag[cur]
                p_cur = canon_pos[cur]
                for nb in adj[cur]:
                    if canon_part[nb] != 1:
                        continue
                    nd = d_cur + math.dist(p_cur, canon_pos[nb])
                    if nd + 1e-9 < best_dist[nb]:
                        best_dist[nb] = nd
                        geo_tag[nb] = ct
                        heapq.heappush(pq, (nd, nb))
            for u in range(m):
                if canon_part[u] == 1 and geo_tag[u] in (2, 3):
                    canon_part[u] = geo_tag[u]

    # Flag triangles belonging to floater crumbs (-1) or accidental hand-to-leg bridges below 0.56 * body_h
    bad_tri_indices = []
    bridge_cut_z = min_z + 0.56 * body_h
    severed_any_bridge = False
    for ti, (i0, i1, i2) in enumerate(tris):
        c0, c1, c2 = v_to_canon[i0], v_to_canon[i1], v_to_canon[i2]
        ps = (canon_part[c0], canon_part[c1], canon_part[c2])
        if -1 in ps:
            bad_tri_indices.append(ti)
            continue
        if 1 in ps and (2 in ps or 3 in ps):
            if max(canon_pos[c0][2], canon_pos[c1][2], canon_pos[c2][2]) < bridge_cut_z:
                bad_tri_indices.append(ti)
                severed_any_bridge = True
                for a, d in ((c0, c1), (c1, c2), (c2, c0)):
                    if canon_part[a] != canon_part[d]:
                        adj_sets[a].discard(d)
                        adj_sets[d].discard(a)
    if severed_any_bridge:
        adj = [list(s) for s in adj_sets]

    # 4. Sub-crotch Left vs. Right leg island separation (`z < crotch_z`)
    crotch_z = min_z + body_h * 0.42
    canon_leg = [0] * m
    vis_l = [False] * m
    leg_comps = []
    for u in range(m):
        if canon_part[u] != 1 or canon_pos[u][2] >= crotch_z or vis_l[u]:
            continue
        q = deque([u])
        vis_l[u] = True
        comp = []
        c_min_z = canon_pos[u][2]
        min_vx = max_vx = canon_pos[u][0] - cx
        sum_vx = 0.0
        while q:
            cur = q.popleft()
            comp.append(cur)
            vx = canon_pos[cur][0] - cx
            pz = canon_pos[cur][2]
            if pz < c_min_z:
                c_min_z = pz
            if vx < min_vx:
                min_vx = vx
            if vx > max_vx:
                max_vx = vx
            sum_vx += vx
            for nb in adj[cur]:
                if canon_part[nb] == 1 and canon_pos[nb][2] < crotch_z and not vis_l[nb]:
                    vis_l[nb] = True
                    q.append(nb)
        if c_min_z < min_z + 0.12 * body_h and len(comp) >= max(4, int(0.005 * m)):
            leg_comps.append((comp, min_vx, max_vx, sum_vx / len(comp)))

    sep_l = any(mv > 0.0 and min_vx > -0.04 * w for _c, min_vx, _mx, mv in leg_comps)
    sep_r = any(mv < 0.0 and max_vx < +0.04 * w for _c, _mn, max_vx, mv in leg_comps)
    sep_legs = sep_l and sep_r
    if sep_legs:
        for comp, min_vx, max_vx, mv in leg_comps:
            if mv > 0.0 and min_vx > -0.04 * w:
                for k in comp:
                    canon_leg[k] = 1
            elif mv < 0.0 and max_vx < +0.04 * w:
                for k in comp:
                    canon_leg[k] = 2

    # 5. Adaptive anatomical bone landmarks measured directly from the classified limbs
    leg_vxs = sorted(
        abs(canon_pos[u][0] - cx)
        for u in range(m)
        if canon_part[u] == 1 and (min_z + 0.10 * body_h) <= canon_pos[u][2] <= (min_z + 0.38 * body_h)
    )
    leg_x = (
        max(w * 0.09, min(w * 0.24, leg_vxs[len(leg_vxs) // 2]))
        if len(leg_vxs) >= 8
        else w * 0.13
    )

    arm_pts = [(abs(canon_pos[u][0] - cx), canon_pos[u][2]) for u in range(m) if canon_part[u] in (2, 3)]
    if len(arm_pts) >= 6:
        arm_zs = sorted(z for _ax, z in arm_pts)
        arm_xs = sorted(ax for ax, _z in arm_pts)
        hand_z = max(
            min_z + 0.26 * body_h,
            min(min_z + 0.54 * body_h, arm_zs[max(0, int(0.04 * len(arm_zs)))]),
        )
        hand_x = max(
            w * 0.34,
            min(w * 0.49, arm_xs[min(len(arm_xs) - 1, int(0.92 * len(arm_xs)))]),
        )
    else:
        hand_z = min_z + 0.36 * body_h
        hand_x = w * 0.46

    hip_z = min_z + body_h * 0.48
    knee_z = min_z + body_h * 0.26
    neck_z = min_z + body_h * 0.79
    shoulder_z = min_z + body_h * 0.74
    shoulder_x = max(leg_x * 1.15, w * 0.19)
    elbow_x = 0.5 * (shoulder_x + hand_x)
    elbow_z = 0.5 * (shoulder_z + hand_z) + 0.02 * body_h

    bones_spec = [
        ("Root", (cx, cy, hip_z), (cx, cy, neck_z), None),
        ("Pelvis", (cx, cy, hip_z), (cx, cy, min_z + body_h * 0.34), "Root"),
        ("Head", (cx, cy, neck_z), (cx, cy, max_z), "Root"),
        ("Thigh_L", (cx + leg_x, cy, hip_z), (cx + leg_x, cy, knee_z), "Root"),
        ("Shin_L", (cx + leg_x, cy, knee_z), (cx + leg_x, cy, min_z), "Thigh_L"),
        ("Thigh_R", (cx - leg_x, cy, hip_z), (cx - leg_x, cy, knee_z), "Root"),
        ("Shin_R", (cx - leg_x, cy, knee_z), (cx - leg_x, cy, min_z), "Thigh_R"),
        ("UpperArm_L", (cx + shoulder_x, cy, shoulder_z), (cx + elbow_x, cy, elbow_z), "Root"),
        ("Forearm_L", (cx + elbow_x, cy, elbow_z), (cx + hand_x, cy, hand_z), "UpperArm_L"),
        ("UpperArm_R", (cx - shoulder_x, cy, shoulder_z), (cx - elbow_x, cy, elbow_z), "Root"),
        ("Forearm_R", (cx - elbow_x, cy, elbow_z), (cx - hand_x, cy, hand_z), "UpperArm_R"),
    ]

    return {
        "body_h": body_h,
        "armpit_z": armpit_z,
        "hip_z": hip_z,
        "knee_z": knee_z,
        "neck_z": neck_z,
        "shoulder_z": shoulder_z,
        "leg_x": leg_x,
        "shoulder_x": shoulder_x,
        "sep_legs": sep_legs,
        "has_arm_islands": any(p in (2, 3) for p in canon_part),
        "canon_pos": canon_pos,
        "v_to_canon": v_to_canon,
        "adj": adj,
        "canon_part": canon_part,
        "canon_leg": canon_leg,
        "bad_tri_indices": bad_tri_indices,
        "bones_spec": bones_spec,
    }


def compute_smooth_skin_weights(topo, b, smoothing_passes: int = 8, top_k: int = 3):
    """Computes C1-continuous capsule skinning weights with topological limb isolation and
    welded-edge Laplacian smoothing (fast vectorized NumPy inside Blender; stdlib fallback for tests).
    """
    canon_pos = topo["canon_pos"]
    v_to_canon = topo["v_to_canon"]
    adj = topo["adj"]
    canon_part = topo["canon_part"]
    canon_leg = topo["canon_leg"]
    bones_spec = topo["bones_spec"]

    m = len(canon_pos)
    num_bones = len(bones_spec)
    cx = b["center_x"]
    min_z = b["min_z"]
    w = max(1e-4, b["wingspan"])
    body_h = topo["body_h"]
    armpit_z = topo["armpit_z"]
    hip_z = topo["hip_z"]
    knee_z = topo["knee_z"]
    neck_z = topo["neck_z"]
    shoulder_z = topo["shoulder_z"]
    leg_x = topo["leg_x"]
    shoulder_x = topo["shoulder_x"]
    sep_legs = topo["sep_legs"]
    has_arm_islands = topo["has_arm_islands"]

    sigma = max(1e-4, body_h * 0.055)
    sigma2 = sigma * sigma
    ramp = max(1e-4, body_h * 0.06)

    if np is not None:
        cp = np.asarray(canon_pos, dtype=np.float64)
        part_arr = np.asarray(canon_part, dtype=np.int32)
        leg_arr = np.asarray(canon_leg, dtype=np.int32)
        vx = cp[:, 0] - cx
        avx = np.abs(vx)
        pz = cp[:, 2]

        canon_W = np.zeros((m, num_bones), dtype=np.float64)
        for bi, (bname, hd_t, tl_t, _parent) in enumerate(bones_spec):
            hd = np.asarray(hd_t, dtype=np.float64)
            tl = np.asarray(tl_t, dtype=np.float64)
            ab = tl - hd
            ab_len_sq = float(np.dot(ab, ab))
            if ab_len_sq < 1e-8:
                diff = cp - hd[None, :]
            else:
                t = np.clip(((cp - hd[None, :]) @ ab) / ab_len_sq, 0.0, 1.0)
                diff = cp - (hd[None, :] + t[:, None] * ab[None, :])
            d2 = np.sum(diff * diff, axis=1)

            allowed = np.ones(m, dtype=bool)
            if bname not in ("UpperArm_L", "Forearm_L"):
                allowed &= part_arr != 2
            if bname not in ("UpperArm_R", "Forearm_R"):
                allowed &= part_arr != 3
            if "Forearm" in bname or bname == "Head":
                allowed &= part_arr != 1
            elif "UpperArm" in bname:
                allowed &= ~((part_arr == 1) & (pz < min_z + 0.56 * body_h))

            if bname not in ("Thigh_L", "Shin_L", "Pelvis", "Root"):
                allowed &= leg_arr != 1
            if bname not in ("Thigh_R", "Shin_R", "Pelvis", "Root"):
                allowed &= leg_arr != 2
            if bname in ("Pelvis", "Root"):
                allowed &= ~(((leg_arr == 1) | (leg_arr == 2)) & (pz < min_z + 0.32 * body_h))

            if bname.endswith("_L"):
                allowed &= vx >= -0.02 * w
            elif bname.endswith("_R"):
                allowed &= vx <= +0.02 * w

            pen = np.zeros(m, dtype=np.float64)
            if bname.endswith("_L"):
                pen += (np.maximum(0.0, (leg_x * 0.20) - vx) / ramp) ** 2
            elif bname.endswith("_R"):
                pen += (np.maximum(0.0, vx - (-leg_x * 0.20)) / ramp) ** 2

            if bname == "Head":
                pen += (np.maximum(0.0, (neck_z - 0.02 * body_h) - pz) / ramp) ** 2
                pen += np.where(
                    pz < neck_z + 0.06 * body_h,
                    (np.maximum(0.0, avx - shoulder_x * 0.85) / ramp) ** 2,
                    0.0,
                )
            elif "UpperArm" in bname:
                pen += (np.maximum(0.0, shoulder_x * 0.82 - avx) / ramp) ** 2
                pen += (np.maximum(0.0, (min_z + 0.58 * body_h) - pz) / ramp) ** 2
                pen += (np.maximum(0.0, pz - (neck_z + 0.04 * body_h)) / ramp) ** 2
                pen += np.where(
                    part_arr == 1,
                    (np.maximum(0.0, armpit_z - pz) / (ramp * 0.75)) ** 2,
                    0.0,
                )
            elif "Forearm" in bname:
                pen += (np.maximum(0.0, shoulder_x * 1.05 - avx) / ramp) ** 2
                pen += (np.maximum(0.0, pz - (shoulder_z - 0.02 * body_h)) / ramp) ** 2
                if not has_arm_islands:
                    pen += (np.maximum(0.0, (min_z + 0.32 * body_h) - pz) / ramp) ** 2
            elif "Thigh" in bname:
                pen += (np.maximum(0.0, pz - (hip_z + 0.04 * body_h)) / ramp) ** 2
                if not sep_legs:
                    pen += np.where(
                        (leg_arr == 0) & (pz > min_z + 0.18 * body_h),
                        (np.maximum(0.0, leg_x * 0.45 - avx) / ramp) ** 2,
                        0.0,
                    )
            elif "Shin" in bname:
                pen += (np.maximum(0.0, pz - (knee_z + 0.06 * body_h)) / ramp) ** 2
            elif bname == "Pelvis":
                pen += (np.maximum(0.0, (min_z + 0.36 * body_h) - pz) / ramp) ** 2
                pen += (np.maximum(0.0, pz - (hip_z + 0.08 * body_h)) / ramp) ** 2
                pen += (np.maximum(0.0, avx - leg_x * 1.35) / (ramp * 1.5)) ** 2
            elif bname == "Root":
                pen += (np.maximum(0.0, (hip_z - 0.04 * body_h) - pz) / ramp) ** 2
                pen += (np.maximum(0.0, pz - (neck_z + 0.03 * body_h)) / ramp) ** 2
                pen += np.where(
                    pz > armpit_z,
                    (np.maximum(0.0, avx - shoulder_x * 1.15) / (ramp * 1.5)) ** 2,
                    0.0,
                )

            eff_d2 = d2 + pen * sigma2 * 2.5
            canon_W[:, bi] = np.where(allowed, 1.0 / (((eff_d2 / sigma2) ** 2) + 1e-6), 0.0)

        row_sums = canon_W.sum(axis=1, keepdims=True)
        zero_rows = (row_sums[:, 0] <= 0.0)
        if np.any(zero_rows):
            canon_W[zero_rows, 0] = 1.0
            row_sums = canon_W.sum(axis=1, keepdims=True)
        canon_W /= row_sums

        # Deduplicated undirected welded edges for vectorized Laplacian smoothing
        eu_list = []
        ev_list = []
        deg = np.zeros(m, dtype=np.float64)
        for u, nbs in enumerate(adj):
            deg[u] = float(len(nbs))
            for v in nbs:
                if u < v:
                    eu_list.append(u)
                    ev_list.append(v)
        eu = np.asarray(eu_list, dtype=np.int32)
        ev = np.asarray(ev_list, dtype=np.int32)
        active = (deg > 0.0) & (part_arr != -1)
        inv_deg = np.where(active, 0.5 / np.maximum(deg, 1.0), 0.0)[:, None]

        for _ in range(smoothing_passes):
            nb_sum = np.zeros_like(canon_W)
            if eu.size > 0:
                np.add.at(nb_sum, eu, canon_W[ev])
                np.add.at(nb_sum, ev, canon_W[eu])
            canon_W = np.where(active[:, None], 0.5 * canon_W + nb_sum * inv_deg, canon_W)

        k_keep = min(top_k, num_bones)
        part_idx = np.argpartition(canon_W, -k_keep, axis=1)[:, -k_keep:]
        filtered = np.zeros_like(canon_W)
        r_idx = np.arange(m)[:, None]
        filtered[r_idx, part_idx] = canon_W[r_idx, part_idx]
        f_sums = filtered.sum(axis=1, keepdims=True)
        f_sums[f_sums <= 0.0] = 1.0
        canon_norm = filtered / f_sums
        return canon_norm[np.asarray(v_to_canon, dtype=np.int32)]

    # Pure-Python stdlib fallback (identical math for standalone test runners without numpy)
    canon_W_py = [[0.0] * num_bones for _ in range(m)]
    for u in range(m):
        px, py, pz = canon_pos[u]
        vx = px - cx
        avx = abs(vx)
        part = canon_part[u]
        leg_tag = canon_leg[u]

        for bi, (bname, hd, tl, _parent) in enumerate(bones_spec):
            if part == 2 and bname not in ("UpperArm_L", "Forearm_L"):
                continue
            if part == 3 and bname not in ("UpperArm_R", "Forearm_R"):
                continue
            if part == 1:
                if "Forearm" in bname or bname == "Head":
                    continue
                if "UpperArm" in bname and pz < min_z + 0.56 * body_h:
                    continue
            if leg_tag == 1 and bname not in ("Thigh_L", "Shin_L", "Pelvis", "Root"):
                continue
            if leg_tag == 2 and bname not in ("Thigh_R", "Shin_R", "Pelvis", "Root"):
                continue
            if leg_tag in (1, 2) and pz < min_z + 0.32 * body_h and bname in ("Pelvis", "Root"):
                continue
            if bname.endswith("_L") and vx < -0.02 * w:
                continue
            if bname.endswith("_R") and vx > +0.02 * w:
                continue

            ab0, ab1, ab2 = tl[0] - hd[0], tl[1] - hd[1], tl[2] - hd[2]
            ab_len_sq = ab0 * ab0 + ab1 * ab1 + ab2 * ab2
            if ab_len_sq < 1e-8:
                dx, dy, dz = px - hd[0], py - hd[1], pz - hd[2]
            else:
                t = max(0.0, min(1.0, ((px - hd[0]) * ab0 + (py - hd[1]) * ab1 + (pz - hd[2]) * ab2) / ab_len_sq))
                dx = px - (hd[0] + t * ab0)
                dy = py - (hd[1] + t * ab1)
                dz = pz - (hd[2] + t * ab2)
            d2 = dx * dx + dy * dy + dz * dz

            pen = 0.0
            if bname.endswith("_L"):
                pen += (_smooth_pos((leg_x * 0.20) - vx) / ramp) ** 2
            elif bname.endswith("_R"):
                pen += (_smooth_pos(vx - (-leg_x * 0.20)) / ramp) ** 2

            if bname == "Head":
                pen += (_smooth_pos((neck_z - 0.02 * body_h) - pz) / ramp) ** 2
                if pz < neck_z + 0.06 * body_h:
                    pen += (_smooth_pos(avx - shoulder_x * 0.85) / ramp) ** 2
            elif "UpperArm" in bname:
                pen += (_smooth_pos(shoulder_x * 0.82 - avx) / ramp) ** 2
                pen += (_smooth_pos((min_z + 0.58 * body_h) - pz) / ramp) ** 2
                pen += (_smooth_pos(pz - (neck_z + 0.04 * body_h)) / ramp) ** 2
                if part == 1:
                    pen += (_smooth_pos(armpit_z - pz) / (ramp * 0.75)) ** 2
            elif "Forearm" in bname:
                pen += (_smooth_pos(shoulder_x * 1.05 - avx) / ramp) ** 2
                pen += (_smooth_pos(pz - (shoulder_z - 0.02 * body_h)) / ramp) ** 2
                if not has_arm_islands:
                    pen += (_smooth_pos((min_z + 0.32 * body_h) - pz) / ramp) ** 2
            elif "Thigh" in bname:
                pen += (_smooth_pos(pz - (hip_z + 0.04 * body_h)) / ramp) ** 2
                if leg_tag == 0 and not sep_legs and pz > min_z + 0.18 * body_h:
                    pen += (_smooth_pos(leg_x * 0.45 - avx) / ramp) ** 2
            elif "Shin" in bname:
                pen += (_smooth_pos(pz - (knee_z + 0.06 * body_h)) / ramp) ** 2
            elif bname == "Pelvis":
                pen += (_smooth_pos((min_z + 0.36 * body_h) - pz) / ramp) ** 2
                pen += (_smooth_pos(pz - (hip_z + 0.08 * body_h)) / ramp) ** 2
                pen += (_smooth_pos(avx - leg_x * 1.35) / (ramp * 1.5)) ** 2
            elif bname == "Root":
                pen += (_smooth_pos((hip_z - 0.04 * body_h) - pz) / ramp) ** 2
                pen += (_smooth_pos(pz - (neck_z + 0.03 * body_h)) / ramp) ** 2
                if pz > armpit_z:
                    pen += (_smooth_pos(avx - shoulder_x * 1.15) / (ramp * 1.5)) ** 2

            eff_d2 = d2 + pen * sigma2 * 2.5
            canon_W_py[u][bi] = 1.0 / (((eff_d2 / sigma2) ** 2) + 1e-6)

        rs = sum(canon_W_py[u])
        if rs > 0.0:
            inv_s = 1.0 / rs
            for bi in range(num_bones):
                canon_W_py[u][bi] *= inv_s
        else:
            canon_W_py[u][0] = 1.0

    for _ in range(smoothing_passes):
        next_W = [row[:] for row in canon_W_py]
        for u in range(m):
            nbs = adj[u]
            if not nbs or canon_part[u] == -1:
                continue
            inv_d = 0.5 / len(nbs)
            wu = canon_W_py[u]
            nw = [0.5 * wu[bi] for bi in range(num_bones)]
            for v in nbs:
                wv = canon_W_py[v]
                for bi in range(num_bones):
                    nw[bi] += inv_d * wv[bi]
            next_W[u] = nw
        canon_W_py = next_W

    canon_filtered = []
    for u in range(m):
        ranked = sorted(((canon_W_py[u][bi], bi) for bi in range(num_bones)), reverse=True)[:top_k]
        s = sum(wt for wt, _ in ranked) or 1.0
        row = [0.0] * num_bones
        for wt, bi in ranked:
            row[bi] = wt / s
        canon_filtered.append(row)

    return [canon_filtered[c] for c in v_to_canon]


def compute_humanoid_rig_and_weights(verts_w, tris, b):
    """Standalone entry point returning `(bones_spec, clean_tris, weights_per_vert, bad_tri_indices)`."""
    topo = analyze_humanoid_topology(verts_w, tris, b)
    bad_set = set(topo["bad_tri_indices"])
    clean_tris = [t for idx, t in enumerate(tris) if idx not in bad_set]
    weights = compute_smooth_skin_weights(topo, b)
    return topo["bones_spec"], clean_tris, weights, topo["bad_tri_indices"]


def _extract_blender_world_verts_and_tris(char_obj):
    mesh = char_obj.data
    mesh.calc_loop_triangles()
    num_verts = len(mesh.vertices)
    verts_local = np.empty((num_verts, 3), dtype=np.float64)
    mesh.vertices.foreach_get("co", verts_local.ravel())
    mat_world = np.array(char_obj.matrix_world, dtype=np.float64)
    verts_w = ((verts_local @ mat_world[:3, :3].T) + mat_world[:3, 3]).tolist()

    num_tris = len(mesh.loop_triangles)
    tri_verts = np.empty((num_tris, 3), dtype=np.int32)
    tri_polys = np.empty(num_tris, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri_verts.ravel())
    mesh.loop_triangles.foreach_get("polygon_index", tri_polys)
    return verts_w, tri_verts.tolist(), tri_polys.tolist()


def _refresh_bounds_from_verts(verts_w, b):
    xs = [v[0] for v in verts_w]
    ys = [v[1] for v in verts_w]
    zs = [v[2] for v in verts_w]
    b["min_x"], b["max_x"] = min(xs), max(xs)
    b["min_y"], b["max_y"] = min(ys), max(ys)
    b["min_z"], b["max_z"] = min(zs), max(zs)
    b["height"] = max(1e-4, b["max_z"] - b["min_z"])
    b["wingspan"] = max(1e-4, b["max_x"] - b["min_x"])
    b["center_x"] = 0.5 * (b["min_x"] + b["max_x"])
    b["center_y"] = 0.5 * (b["min_y"] + b["max_y"])
    b["center_z"] = 0.5 * (b["min_z"] + b["max_z"])


def build_rig_and_bind(scene, char_obj, b):
    verts_w, tris, tri_polys = _extract_blender_world_verts_and_tris(char_obj)
    topo = analyze_humanoid_topology(verts_w, tris, b)

    # Remove tiny disconnected Stage-2 floater crumbs and any accidental hand-to-leg contact bridges
    if bmesh is not None and topo["bad_tri_indices"]:
        mesh = char_obj.data
        bad_poly_set = {tri_polys[ti] for ti in topo["bad_tri_indices"]}
        if 0 < len(bad_poly_set) < int(0.25 * max(1, len(mesh.polygons))):
            bm = bmesh.new()
            bm.from_mesh(mesh)
            bm.faces.ensure_lookup_table()
            to_del = [bm.faces[pi] for pi in bad_poly_set if 0 <= pi < len(bm.faces)]
            if to_del:
                bmesh.ops.delete(bm, geom=to_del, context="FACES")
                bm.to_mesh(mesh)
                mesh.update()
                bpy.context.view_layer.update()
                verts_w, tris, _ = _extract_blender_world_verts_and_tris(char_obj)
                if verts_w and tris:
                    _refresh_bounds_from_verts(verts_w, b)
                    topo = analyze_humanoid_topology(verts_w, tris, b)
            bm.free()

    bones_spec = topo["bones_spec"]
    norm_weights = compute_smooth_skin_weights(topo, b)

    armature_data = bpy.data.armatures.new("CharArmature")
    armature_obj = bpy.data.objects.new("CharArmature", armature_data)
    scene.collection.objects.link(armature_obj)
    bpy.context.view_layer.objects.active = armature_obj

    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = armature_data.edit_bones
    created_bones = {}
    for bname, hd, tl, parent_name in bones_spec:
        eb = edit_bones.new(bname)
        eb.head = hd
        eb.tail = tl
        if parent_name is not None:
            eb.parent = created_bones[parent_name]
        created_bones[bname] = eb

    bpy.ops.armature.select_all(action="SELECT")
    bpy.ops.armature.calculate_roll(type="GLOBAL_POS_Y")
    bpy.ops.object.mode_set(mode="OBJECT")

    char_obj.modifiers.clear()
    char_obj.parent = armature_obj
    arm_mod = char_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = armature_obj
    arm_mod.use_deform_preserve_volume = True

    mesh = char_obj.data
    char_obj.vertex_groups.clear()
    bone_names = [bname for bname, _hd, _tl, _p in bones_spec]
    vgroups = {name: char_obj.vertex_groups.new(name=name) for name in bone_names}

    for b_idx, name in enumerate(bone_names):
        vg = vgroups[name]
        w_col = norm_weights[:, b_idx]
        nonzero_indices = np.where(w_col > 1e-3)[0]
        for v_idx in nonzero_indices:
            vg.add([int(v_idx)], float(w_col[v_idx]), "REPLACE")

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
