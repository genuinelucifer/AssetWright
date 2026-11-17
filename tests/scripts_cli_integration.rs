//! Phase 3 integration tests: Python (`scripts/image_creator.py`, `scripts/image_to_3d.py`)
//! CLI argument & error handling, plus end-to-end headless Blender 5.x auto-rigging and
//! `6×3` RGBA spritesheet + `spritesheet_meta.json` generation (`scripts/blender_3d_to_spritesheet.py`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use assetwright::config::{AppConfig, BinaryStatus};
use assetwright::state::{SpritesheetMeta, decode_color_image};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn integration_python_scripts_cli_help_and_validation() {
    let cfg = AppConfig::default();
    let python = cfg.effective_image_python();
    let root = repo_root();

    let img_script = root.join("scripts/image_creator.py");
    let h3d_script = root.join("scripts/image_to_3d.py");
    assert!(img_script.is_file(), "Missing {}", img_script.display());
    assert!(h3d_script.is_file(), "Missing {}", h3d_script.display());

    // 1. `image_creator.py --help`
    let help_img = Command::new(&python)
        .arg(&img_script)
        .arg("--help")
        .output()
        .expect("spawn python scripts/image_creator.py --help");
    assert!(
        help_img.status.success(),
        "image_creator.py --help failed: {}",
        String::from_utf8_lossy(&help_img.stderr)
    );
    let stdout_img = String::from_utf8_lossy(&help_img.stdout);
    for expected_flag in [
        "--prompt",
        "--output",
        "--raw-output",
        "--model-id",
        "--steps",
        "--guidance-scale",
        "--seed",
        "--no-pose-wrapper",
    ] {
        assert!(
            stdout_img.contains(expected_flag),
            "Missing {expected_flag} in image_creator.py --help:\n{stdout_img}"
        );
    }

    // 2. Empty prompt validation fails fast before loading any heavy GPU models
    let empty_prompt = Command::new(&python)
        .arg(&img_script)
        .args(["--prompt", "   ", "--output", "/tmp/unused_out.png"])
        .output()
        .expect("spawn image_creator.py with empty prompt");
    assert!(!empty_prompt.status.success());
    let stderr_empty = String::from_utf8_lossy(&empty_prompt.stderr);
    assert!(
        stderr_empty.contains("--prompt must not be empty"),
        "Unexpected stderr: {stderr_empty}"
    );

    // 3. `image_to_3d.py --help`
    let help_3d = Command::new(&python)
        .arg(&h3d_script)
        .arg("--help")
        .output()
        .expect("spawn python scripts/image_to_3d.py --help");
    assert!(
        help_3d.status.success(),
        "image_to_3d.py --help failed: {}",
        String::from_utf8_lossy(&help_3d.stderr)
    );
    let stdout_3d = String::from_utf8_lossy(&help_3d.stdout);
    for expected_flag in ["--input", "--output", "--model-id"] {
        assert!(
            stdout_3d.contains(expected_flag),
            "Missing {expected_flag} in image_to_3d.py --help:\n{stdout_3d}"
        );
    }

    // 4. Missing input image fails fast before loading Hunyuan3D weights
    let missing_in = Command::new(&python)
        .arg(&h3d_script)
        .args([
            "--input",
            "/tmp/definitely_nonexistent_assetwright_input_rgba.png",
            "--output",
            "/tmp/unused_out.glb",
        ])
        .output()
        .expect("spawn image_to_3d.py with missing input");
    assert!(!missing_in.status.success());
    let stderr_missing = String::from_utf8_lossy(&missing_in.stderr);
    assert!(
        stderr_missing.contains("Input image not found"),
        "Unexpected stderr: {stderr_missing}"
    );
}

#[test]
fn integration_headless_blender_rig_and_spritesheet_baking() {
    let cfg = AppConfig::default();
    let BinaryStatus::Valid(blender_bin) = cfg.validate_blender_path() else {
        eprintln!(
            "Skipping headless Blender integration test: blender not found at '{}'",
            cfg.blender_bin
        );
        return;
    };

    let tmp_dir = std::env::temp_dir().join("assetwright_phase3_blender_test");
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("create temp test dir");

    let synthetic_glb = tmp_dir.join("synthetic_humanoid.glb");
    let sheet_png = tmp_dir.join("character_spritesheet.png");
    let frames_dir = tmp_dir.join("frames");
    let meta_json = tmp_dir.join("spritesheet_meta.json");

    // Step 1: Export a synthetic A-pose humanoid .glb using headless Blender
    let build_humanoid_py = format!(
        r#"
import bpy, math
bpy.ops.wm.read_factory_settings(use_empty=True)

mat = bpy.data.materials.new("HeroMat")
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
if bsdf:
    bsdf.inputs[0].default_value = (0.90, 0.42, 0.18, 1.0)

parts = []
def add_box(name, loc, scale, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    obj.data.materials.append(mat)
    parts.append(obj)

# Torso + Head + Separated Legs + 45-degree A-pose Arms
add_box("Torso", (0.0, 0.0, 1.05), (0.36, 0.22, 0.56))
add_box("Head",  (0.0, 0.0, 1.52), (0.26, 0.26, 0.28))
add_box("Leg_L", (0.12, 0.0, 0.40), (0.13, 0.15, 0.78))
add_box("Leg_R", (-0.12, 0.0, 0.40), (0.13, 0.15, 0.78))
add_box("Arm_L", (0.38, 0.0, 0.98), (0.48, 0.11, 0.11), (0.0, math.radians(40), 0.0))
add_box("Arm_R", (-0.38, 0.0, 0.98), (0.48, 0.11, 0.11), (0.0, math.radians(-40), 0.0))

bpy.ops.object.select_all(action='SELECT')
bpy.context.view_layer.objects.active = parts[0]
bpy.ops.object.join()
bpy.ops.export_scene.gltf(filepath=r"{glb_out}", export_format='GLB')
"#,
        glb_out = synthetic_glb.display()
    );

    let export_out = Command::new(&blender_bin)
        .args(["-b", "--python-expr", &build_humanoid_py])
        .output()
        .expect("spawn blender to export synthetic A-pose humanoid .glb");
    assert!(
        export_out.status.success() && synthetic_glb.is_file(),
        "Synthetic GLB export failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&export_out.stdout),
        String::from_utf8_lossy(&export_out.stderr)
    );

    // Verify `egui_model_viewer` parses the generated .glb cleanly
    let parsed_mesh =
        egui_model_viewer::load_glb(&synthetic_glb).expect("egui_model_viewer load_glb");
    assert!(!parsed_mesh.primitives.is_empty());
    assert!(parsed_mesh.bounding_radius > 0.1);

    // Step 2: Run `scripts/blender_3d_to_spritesheet.py` at 64x64 frame size
    let blender_script = repo_root().join("scripts/blender_3d_to_spritesheet.py");
    let bake_out = Command::new(&blender_bin)
        .arg("-b")
        .arg("-P")
        .arg(&blender_script)
        .arg("--")
        .arg(&synthetic_glb)
        .arg("--output")
        .arg(&sheet_png)
        .arg("--frames-dir")
        .arg(&frames_dir)
        .arg("--meta")
        .arg(&meta_json)
        .arg("--view-side")
        .arg("LEFT")
        .arg("--frame-size")
        .arg("64")
        .output()
        .expect("spawn headless blender spritesheet baker");

    let bake_stdout = String::from_utf8_lossy(&bake_out.stdout);
    let bake_stderr = String::from_utf8_lossy(&bake_out.stderr);
    assert!(
        bake_out.status.success(),
        "blender_3d_to_spritesheet.py failed:\nstdout:\n{bake_stdout}\nstderr:\n{bake_stderr}"
    );
    assert!(bake_stdout.contains("[STAGE]"));
    assert!(bake_stdout.contains("[OUTPUT]"));
    assert!(bake_stdout.contains("[META]"));

    // Verify all 12 individual frames exist
    for expected_frame in [
        "walk_00.png",
        "walk_01.png",
        "walk_02.png",
        "walk_03.png",
        "walk_04.png",
        "walk_05.png",
        "idle_00.png",
        "idle_01.png",
        "idle_02.png",
        "idle_03.png",
        "jump.png",
        "fall.png",
    ] {
        assert!(
            frames_dir.join(expected_frame).is_file(),
            "Missing rendered frame {expected_frame}"
        );
    }

    // Verify packed RGBA spritesheet dimensions (6 cols * 64 = 384, 3 rows * 64 = 192) & non-empty alpha
    let decoded_sheet = decode_color_image(&sheet_png).expect("decode baked spritesheet");
    assert_eq!(decoded_sheet.size, [384, 192]);
    let non_transparent_pixels = decoded_sheet
        .pixels
        .iter()
        .filter(|px| px.a() > 10)
        .count();
    assert!(
        non_transparent_pixels > 200,
        "Expected rendered character pixels in spritesheet, got only {non_transparent_pixels} opaque pixels"
    );

    // Verify `spritesheet_meta.json` matches Rust `SpritesheetMeta` schema
    let raw_meta = fs::read_to_string(&meta_json).expect("read spritesheet_meta.json");
    let meta: SpritesheetMeta =
        serde_json::from_str(&raw_meta).expect("deserialize SpritesheetMeta");
    assert_eq!(meta.frame_width, 64);
    assert_eq!(meta.frame_height, 64);
    assert_eq!(meta.columns, 6);
    assert_eq!(meta.rows.len(), 3);
    assert_eq!(meta.rows[0].name, "walk");
    assert_eq!(meta.rows[0].frame_count, 6);
    assert_eq!(meta.rows[1].name, "idle");
    assert_eq!(meta.rows[1].frame_count, 4);
    assert_eq!(meta.rows[2].name, "action");
    assert_eq!(meta.rows[2].frame_count, 2);

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn integration_humanoid_rigger_prevents_leg_protrusion_and_arm_bleed() {
    let root = repo_root();
    let scripts_dir = root.join("scripts");

    let verify_py = format!(
        r#"
import math, sys
sys.path.insert(0, {scripts_dir:?})
import blender_3d_to_spritesheet as rig

verts = []
tris = []

def add_prism(x0, x1, y0, y1, z0, z1, nz=14, nx=4):
    ring = []
    for i in range(nx): ring.append((x0 + (x1 - x0) * (i / nx), y0))
    for i in range(nx): ring.append((x1, y0 + (y1 - y0) * (i / nx)))
    for i in range(nx): ring.append((x1 - (x1 - x0) * (i / nx), y1))
    for i in range(nx): ring.append((x0, y1 - (y1 - y0) * (i / nx)))
    nr = len(ring)
    base = len(verts)
    for kz in range(nz + 1):
        z = z0 + (z1 - z0) * (kz / nz)
        for px, py in ring:
            verts.append((px, py, z))
    for kz in range(nz):
        for k in range(nr):
            kn = (k + 1) % nr
            a, b, c, d = base + kz * nr + k, base + kz * nr + kn, base + (kz + 1) * nr + kn, base + (kz + 1) * nr + k
            tris.append((a, b, c))
            tris.append((a, c, d))
    return base, (nz + 1) * nr

# Torso + Head + tall thin antenna spike above z=1.56..1.76
add_prism(-0.18, +0.18, -0.10, +0.10, 0.72, 1.56, nz=14, nx=4)
add_prism(-0.12, -0.10, -0.01, +0.01, 1.56, 1.76, nz=4, nx=2)

# Wide armored Left & Right legs extending past |vx| > 0.30 * wingspan (triggers old in_hand_zone bug!)
leg_l_start, leg_l_cnt = add_prism(+0.03, +0.28, -0.10, +0.10, 0.00, 0.76, nz=16, nx=4)
leg_r_start, leg_r_cnt = add_prism(-0.28, -0.03, -0.10, +0.10, 0.00, 0.76, nz=16, nx=4)

# Relaxed A-pose arms (wingspan ~ 0.88, so outer leg at 0.28 is 0.318 * w > 0.25 * w!)
def add_arm(sign):
    base = len(verts)
    for kz in range(15):
        t = kz / 14.0
        cx_a = sign * (0.18 + 0.24 * t)
        cz_a = 1.18 - 0.58 * t
        for dx, dy in [(-0.04, -0.04), (0.04, -0.04), (0.04, 0.04), (-0.04, 0.04)]:
            verts.append((cx_a + dx, dy, cz_a))
    for kz in range(14):
        for k in range(4):
            kn = (k + 1) % 4
            a, b, c, d = base + kz * 4 + k, base + kz * 4 + kn, base + (kz + 1) * 4 + kn, base + (kz + 1) * 4 + k
            tris.append((a, b, c))
            tris.append((a, c, d))
    return base

arm_l_base = add_arm(+1.0)
arm_r_base = add_arm(-1.0)

# Also inject an accidental fused Stage-2 bridge between Right Hand tip and Right Outer Thigh!
v_hand = arm_r_base + 14 * 4
v_thigh = min(range(leg_r_start, leg_r_start + leg_r_cnt), key=lambda i: (verts[i][0] + 0.28) ** 2 + (verts[i][2] - 0.60) ** 2)
tris.append((v_hand, v_hand + 1, v_thigh))

xs, ys, zs = [v[0] for v in verts], [v[1] for v in verts], [v[2] for v in verts]
bounds = {{
    "min_x": min(xs), "max_x": max(xs),
    "min_y": min(ys), "max_y": max(ys),
    "min_z": min(zs), "max_z": max(zs),
    "height": max(zs) - min(zs),
    "wingspan": max(xs) - min(xs),
    "center_x": 0.5 * (min(xs) + max(xs)),
    "center_y": 0.5 * (min(ys) + max(ys)),
    "center_z": 0.5 * (min(zs) + max(zs)),
}}

topo = rig.analyze_humanoid_topology(verts, tris, bounds)
# 1. Thin antenna spike must not inflate body_h to full raw height (1.76)
assert topo["body_h"] < 1.64, f"Expected antenna-filtered body_h < 1.64, got {{topo['body_h']}}"

bones_spec, clean_tris, weights, bad_tris = rig.compute_humanoid_rig_and_weights(verts, tris, bounds)
bone_names = [bn for bn, _h, _t, _p in bones_spec]
forearm_indices = [i for i, bn in enumerate(bone_names) if "Forearm" in bn or "UpperArm" in bn]

# 2. Accidental hand-to-thigh bridge triangle must be detected & removed
assert len(bad_tris) >= 1, "Expected accidental hand-to-thigh bridge triangle to be flagged"
assert len(clean_tris) < len(tris)

# 3. ZERO leg/knee/thigh vertices below z=0.68 may receive any Forearm or UpperArm weight!
for leg_vi in range(leg_l_start, leg_r_start + leg_r_cnt):
    if verts[leg_vi][2] < 0.68:
        arm_w = sum(weights[leg_vi][bi] for bi in forearm_indices)
        assert arm_w == 0.0, f"Leg vertex {{leg_vi}} at {{verts[leg_vi]}} leaked arm weight {{arm_w}}"

print("OK: zero leg-to-arm weight bleed and clean bridge removal verified.")
"#,
        scripts_dir = scripts_dir.to_string_lossy()
    );

    let out = Command::new("python3")
        .args(["-c", &verify_py])
        .output()
        .expect("run python3 humanoid rigging topology regression test");
    assert!(
        out.status.success(),
        "Humanoid rigger topology test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
