//! Multi-asset taxonomy (`AssetKind`), prompt classification heuristics, and category-specific
//! LLM refinement prompts + Stage 1 diffusion wrappers for Phase 4's 7 asset pipelines.

use serde::{Deserialize, Serialize};

/// Non-humanoid creature rig archetypes supported by `scripts/blender_multi_asset.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CreatureArchetype {
    #[default]
    Quadruped,
    WingedFlyer,
    SlimeBlob,
}

impl CreatureArchetype {
    pub fn as_cli_str(self) -> &'static str {
        match self {
            Self::Quadruped => "quadruped",
            Self::WingedFlyer => "flyer",
            Self::SlimeBlob => "blob",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Quadruped => "Quadruped Beast (4-Leg)",
            Self::WingedFlyer => "Winged / Flying",
            Self::SlimeBlob => "Slime / Floating / Blob",
        }
    }
}

/// Procedural 3D prop baking behaviors in `scripts/blender_multi_asset.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PropAnimStyle {
    #[default]
    TurntableSpin,
    HoverBob,
    StateSequence,
    MultiAngleStatic,
}

impl PropAnimStyle {
    pub fn as_cli_str(self) -> &'static str {
        match self {
            Self::TurntableSpin => "spin",
            Self::HoverBob => "hover",
            Self::StateSequence => "states",
            Self::MultiAngleStatic => "angles",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::TurntableSpin => "360° Spin (Coin/Gem/Pickup)",
            Self::HoverBob => "Floating Hover & Bob",
            Self::StateSequence => "Interactive States (Closed->Open)",
            Self::MultiAngleStatic => "4-Angle Static Ortho Sheet",
        }
    }
}

/// Procedural 2D VFX flipbook presets baked in headless Blender.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum VfxPreset {
    #[default]
    SlashArc,
    Explosion,
    Campfire,
    MagicBurst,
}

impl VfxPreset {
    pub fn as_cli_str(self) -> &'static str {
        match self {
            Self::SlashArc => "slash",
            Self::Explosion => "explosion",
            Self::Campfire => "campfire",
            Self::MagicBurst => "magic",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SlashArc => "Melee Slash Arc",
            Self::Explosion => "Fiery Explosion",
            Self::Campfire => "Looping Campfire",
            Self::MagicBurst => "Arcane Magic Burst",
        }
    }
}

/// Primary asset pipeline category determining which stages and scripts execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AssetKind {
    /// Full 3-stage bipedal A-pose humanoid pipeline (`FLUX.2` -> `Hunyuan3D-2` -> `CharArmature`).
    #[default]
    HumanoidCharacter,
    /// Non-humanoid monster/boss (`FLUX.2` -> `Hunyuan3D-2` -> Creature Rig in Blender).
    CreatureMonster(CreatureArchetype),
    /// 3D-backed world prop/collectible (`FLUX.2` -> `Hunyuan3D-2` -> Prop Baker in Blender).
    Prop3D(PropAnimStyle),
    /// Fast pure-2D icon, weapon, loot item, or portrait (`FLUX.2` + `BiRefNet` + multi-size export).
    ItemIcon2D,
    /// Seamless tileable terrain texture (`FLUX.2` circular Conv2d + 16-tile Autotile synthesis).
    SeamlessTileset,
    /// Multi-layer horizontal-looping 2D parallax environment (`0_sky` .. `3_foreground`).
    ParallaxBackground,
    /// Procedural 2D VFX flipbook rendered directly in headless Blender.
    VfxFlipbook(VfxPreset),
    /// 2D UI panel/button/bar frame with automatic pure-Rust 9-slice margin detection.
    UiNineSlice,
}

impl AssetKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::HumanoidCharacter => "Humanoid Character (3D Rig)",
            Self::CreatureMonster(_) => "Creature / Monster (3D Rig)",
            Self::Prop3D(_) => "World Prop / Object (3D->2D)",
            Self::ItemIcon2D => "2D Item / Icon / Loot (Fast)",
            Self::SeamlessTileset => "Seamless Tileset & Autotile",
            Self::ParallaxBackground => "Parallax Background Layers",
            Self::VfxFlipbook(_) => "2D VFX Flipbook (Procedural)",
            Self::UiNineSlice => "UI Frame / Panel (9-Slice)",
        }
    }

    /// Canonical representative variants for UI combo-box selection.
    pub const ALL_CATEGORIES: [Self; 8] = [
        Self::HumanoidCharacter,
        Self::CreatureMonster(CreatureArchetype::Quadruped),
        Self::Prop3D(PropAnimStyle::TurntableSpin),
        Self::ItemIcon2D,
        Self::SeamlessTileset,
        Self::ParallaxBackground,
        Self::VfxFlipbook(VfxPreset::SlashArc),
        Self::UiNineSlice,
    ];

    pub fn same_top_category(self, other: Self) -> bool {
        std::mem::discriminant(&self) == std::mem::discriminant(&other)
    }

    /// Whether Stage 1 (`FLUX.2` image synthesis) is used by this pipeline.
    pub fn uses_stage1_image(self) -> bool {
        !matches!(self, Self::VfxFlipbook(_))
    }

    /// Whether Stage 2 (`Hunyuan3D-2` mesh reconstruction) is used by this pipeline.
    pub fn uses_stage2_3d(self) -> bool {
        matches!(
            self,
            Self::HumanoidCharacter | Self::CreatureMonster(_) | Self::Prop3D(_)
        )
    }

    /// Whether Stage 3 (Headless Blender rendering) is used by this pipeline.
    pub fn uses_stage3_blender(self) -> bool {
        matches!(
            self,
            Self::HumanoidCharacter
                | Self::CreatureMonster(_)
                | Self::Prop3D(_)
                | Self::VfxFlipbook(_)
        )
    }

    /// Whether this asset pipeline uses named animation clip lists (`Clips:`).
    pub fn uses_animation_clips(self) -> bool {
        matches!(self, Self::HumanoidCharacter | Self::CreatureMonster(_))
    }

    /// Context-aware animation clip preset buttons `(label, csv)` tailored to this asset type.
    pub fn clip_presets(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::HumanoidCharacter => &[
                ("Core", "walk,idle,action"),
                ("+Combat", "walk,idle,run,slash,action,hurt,death"),
                ("All", "walk,idle,run,dash,slash,shoot,cast,action,hurt,death"),
            ],
            Self::CreatureMonster(CreatureArchetype::WingedFlyer) => &[
                ("Core", "fly,idle"),
                ("+Combat", "fly,idle,dive_lunge,hurt,death"),
                ("All", "fly,idle,swoop,dive_lunge,hurt,death"),
            ],
            Self::CreatureMonster(CreatureArchetype::SlimeBlob) => &[
                ("Core", "slither,idle"),
                ("+Combat", "slither,idle,lunge,hurt,death"),
                ("All", "slither,bounce,idle,lunge,hurt,death"),
            ],
            Self::CreatureMonster(CreatureArchetype::Quadruped) => &[
                ("Core", "stride,idle"),
                ("+Combat", "stride,idle,lunge,hurt,death"),
                ("All", "stride,pounce,idle,bite,lunge,hurt,death"),
            ],
            _ => &[],
        }
    }

    /// Default animation clips CSV for this asset category (empty when not clip-driven).
    pub fn default_clips_csv(self) -> &'static str {
        self.clip_presets()
            .first()
            .map(|(_, csv)| *csv)
            .unwrap_or("")
    }

    /// Returns `true` if `csv` is empty or matches any built-in clip preset across asset types,
    /// allowing automatic preset switching without overwriting a user's custom clip list.
    pub fn is_known_clip_preset(csv: &str) -> bool {
        let trimmed = csv.trim();
        if trimmed.is_empty() {
            return true;
        }
        let all_clip_kinds = [
            Self::HumanoidCharacter,
            Self::CreatureMonster(CreatureArchetype::Quadruped),
            Self::CreatureMonster(CreatureArchetype::WingedFlyer),
            Self::CreatureMonster(CreatureArchetype::SlimeBlob),
        ];
        all_clip_kinds.iter().any(|kind| {
            kind.clip_presets()
                .iter()
                .any(|(_, preset_csv)| *preset_csv == trimmed)
        })
    }

    /// Seamless Conv2d tiling mode flag (`none`, `x`, `xy`) passed to `scripts/image_creator.py`.
    pub fn seamless_mode(self) -> &'static str {
        match self {
            Self::SeamlessTileset => "xy",
            Self::ParallaxBackground => "x",
            _ => "none",
        }
    }

    /// Wraps a refined description for Stage 1 when `--no-pose-wrapper` is used on non-humanoids,
    /// and sanitizes protruding leg-attachment terms on animated `HumanoidCharacter` prompts.
    pub fn format_stage1_prompt(self, core_prompt: &str) -> String {
        let p = core_prompt.trim();
        match self {
            Self::HumanoidCharacter => sanitize_humanoid_leg_protrusions(p),
            Self::CreatureMonster(CreatureArchetype::Quadruped) => format!(
                "clean 2D game creature reference for 3D reconstruction, {p}, standing neutral four-legged side-three-quarter view, clearly separated four legs, flat unlit diffuse albedo, solid #D3D3D3 studio background, no floor shadow"
            ),
            Self::CreatureMonster(CreatureArchetype::WingedFlyer) => format!(
                "clean 2D flying game creature reference for 3D reconstruction, {p}, symmetrical spread wingspan, front orthographic view, flat unlit diffuse albedo, solid #D3D3D3 studio background, no floor shadow"
            ),
            Self::CreatureMonster(CreatureArchetype::SlimeBlob) => format!(
                "clean 2D game monster reference for 3D reconstruction, {p}, centered front orthographic view, readable bold silhouette, flat unlit diffuse albedo, solid #D3D3D3 studio background, no floor shadow"
            ),
            Self::Prop3D(_) => format!(
                "clean 2D game prop reference for 3D reconstruction, single isolated {p}, centered three-quarter orthographic view, crisp readable silhouette, flat unlit albedo shading, solid #D3D3D3 studio background, no floor shadow, no pedestal"
            ),
            Self::ItemIcon2D => format!(
                "2D game inventory icon illustration, single centered {p}, bold readable silhouette, stylized hand-painted game item art, clean edges on solid #D3D3D3 background, no text, no border"
            ),
            Self::SeamlessTileset => format!(
                "seamless repeatable 2D game terrain texture tile, {p}, flat orthographic surface view, uniform even lighting, edge-to-edge pattern continuity, no perspective horizon"
            ),
            Self::ParallaxBackground => format!(
                "2D side-scrolling game environment background vista, {p}, wide horizontal composition, layered atmospheric depth, cohesive game art palette"
            ),
            Self::VfxFlipbook(_) => p.to_string(),
            Self::UiNineSlice => format!(
                "2D game UI rectangular panel frame asset, {p}, symmetrical ornate corners with clean uniform straight horizontal and vertical border edges and flat interior center for nine-slice scaling, front orthographic flat UI art on solid #D3D3D3 background, no text"
            ),
        }
    }

    /// System prompt used by `LlmClient` when refining prompts for non-humanoid categories.
    pub fn llm_refinement_system_prompt(self) -> &'static str {
        match self {
            Self::HumanoidCharacter => crate::llm::CHARACTER_REFINEMENT_SYSTEM_PROMPT,
            Self::CreatureMonster(_) => "\
You are a 2D-to-3D game creature concept prompt engineer. Rewrite the user's idea into ONE concise, comma-separated visual description (45 to 90 words) describing only the creature's anatomy, scales/fur/chitin, colors, eyes/horns/wings, and silhouette clarity. Output ONLY the raw description text, no markdown, no quotes.",
            Self::Prop3D(_) => "\
You are a 2D-to-3D game environment prop prompt engineer. Rewrite the user's idea into ONE concise, comma-separated visual description (40 to 80 words) of a SINGLE isolated 3D-ready game prop: materials, structural shapes, surface wear, and color accents. Do NOT include characters, floors, backgrounds, or dramatic shadows. Output ONLY raw description text.",
            Self::ItemIcon2D => "\
You are a 2D game UI & inventory icon prompt engineer. Expand the user's item idea into ONE concise, comma-separated visual description (35 to 70 words) focusing on iconic silhouette, materials, color contrast, and surface detail suitable for 32x32 to 256x256 icons. Output ONLY raw description text.",
            Self::SeamlessTileset => "\
You are a 2D game tileset texture artist prompt engineer. Rewrite the user's terrain/wall idea into ONE concise, comma-separated seamless material description (35 to 70 words) specifying repeating surface motifs, stone/foliage/metal grain, and balanced color tones without directional shadows or horizons. Output ONLY raw description text.",
            Self::ParallaxBackground => "\
You are a 2D side-scroller environment art director. Rewrite the user's scene idea into ONE concise, comma-separated description (45 to 85 words) emphasizing distant sky mood, mid-ground architectural/natural silhouettes, and atmospheric depth. Output ONLY raw description text.",
            Self::VfxFlipbook(_) => "\
Rewrite the user's visual effect idea into a concise comma-separated 2D game VFX description (colors, energy shape, motion feel). Output ONLY raw text.",
            Self::UiNineSlice => "\
You are a 2D game UI frame designer. Rewrite the user's UI element idea into ONE concise, comma-separated description (35 to 70 words) of a symmetrical rectangular UI panel/frame with distinct decorative corners and uniform straight edges suitable for 9-slice scaling. Output ONLY raw description text.",
        }
    }
}

/// Rewrites explicit leg/hip protrusion phrases (such as thigh holsters, leg pouches, side scabbards,
/// tassets, or knee spikes) into sleek, form-fitting equivalents so Stage 1 humanoid concepts keep
/// clean, streamlined leg silhouettes suitable for 3D reconstruction and skeletal animation.
pub fn sanitize_humanoid_leg_protrusions(prompt: &str) -> String {
    const REPLACEMENTS: &[(&str, &str)] = &[
        ("dual thigh holsters", "sleek flush thigh plating"),
        ("thigh holsters", "sleek flush thigh plating"),
        ("thigh holster", "sleek flush thigh plating"),
        ("leg holsters", "sleek flush leg plating"),
        ("leg holster", "sleek flush leg plating"),
        ("hip holsters", "flush waist trim"),
        ("hip holster", "flush waist trim"),
        ("empty holsters", "flush belt trim"),
        ("empty holster", "flush belt trim"),
        ("thigh pouches", "flush thigh panels"),
        ("thigh pouch", "flush thigh panel"),
        ("leg pouches", "flush leg panels"),
        ("leg pouch", "flush leg panel"),
        ("thigh scabbard", "flush thigh trim"),
        ("leg scabbard", "flush leg trim"),
        ("hip scabbard", "flush waist trim"),
        ("thigh sheath", "flush thigh trim"),
        ("leg sheath", "flush leg trim"),
        ("knee spikes", "smooth flush knee pads"),
        ("shin spikes", "smooth flush shin guards"),
        ("leg spikes", "smooth flush leg guards"),
        ("thigh tassets", "form-fitting hip trim"),
        ("side tassets", "form-fitting hip trim"),
    ];

    let mut out = prompt.trim().to_string();
    for &(needle, replacement) in REPLACEMENTS {
        loop {
            let lower = out.to_ascii_lowercase();
            let Some(idx) = lower.find(needle) else {
                break;
            };
            out.replace_range(idx..idx + needle.len(), replacement);
        }
    }
    out
}

/// Fast, deterministic offline heuristic classifier mapping a user prompt to the best [`AssetKind`].
/// Used both as a fallback when no localhost LLM is online and to validate sub-presets.
pub fn classify_prompt_heuristic(prompt: &str) -> AssetKind {
    let lower = prompt.trim().to_ascii_lowercase();
    let has_any = |words: &[&str]| words.iter().any(|w| lower.contains(w));

    // 1. UI / 9-slice frames
    if has_any(&[
        "nine-slice",
        "9-slice",
        "ui panel",
        "ui frame",
        "dialog box",
        "dialogue box",
        "hud bar",
        "health bar",
        "button frame",
        "window frame",
    ]) {
        return AssetKind::UiNineSlice;
    }

    // 2. VFX flipbooks
    if has_any(&["vfx", "flipbook", "explosion", "muzzle flash", "slash arc", "magic burst", "campfire flame"]) {
        if has_any(&["explosion", "blast", "bomb"]) {
            return AssetKind::VfxFlipbook(VfxPreset::Explosion);
        }
        if has_any(&["campfire", "torch flame", "fire loop"]) {
            return AssetKind::VfxFlipbook(VfxPreset::Campfire);
        }
        if has_any(&["magic", "spell", "arcane", "spark"]) {
            return AssetKind::VfxFlipbook(VfxPreset::MagicBurst);
        }
        return AssetKind::VfxFlipbook(VfxPreset::SlashArc);
    }

    // 3. Seamless tilesets
    if has_any(&[
        "tileset",
        "autotile",
        "seamless tile",
        "ground tile",
        "terrain tile",
        "brick wall tile",
        "dungeon floor",
        "cobblestone",
    ]) {
        return AssetKind::SeamlessTileset;
    }

    // 4. Parallax backgrounds
    if has_any(&[
        "parallax",
        "background",
        "skybox",
        "horizon",
        "mountain vista",
        "cityscape backdrop",
        "scenic backdrop",
    ]) {
        return AssetKind::ParallaxBackground;
    }

    // 5. Pure-2D icons / loot / potions
    if has_any(&[
        "icon",
        "potion",
        "elixir",
        "scroll",
        "badge",
        "emblem",
        "amulet",
        "ring",
        "inventory",
        "portrait",
        "food",
        "apple",
    ]) && !has_any(&["warrior", "knight", "soldier", "character", "hero"])
    {
        return AssetKind::ItemIcon2D;
    }

    // 6. 3D-backed interactive props & collectibles
    if has_any(&[
        "chest",
        "crate",
        "barrel",
        "door",
        "lever",
        "shrine",
        "brazier",
        "lantern",
        "streetlamp",
        "coin",
        "gem",
        "crystal",
        "gear pickup",
        "altar",
        "statue",
        "anvil",
        "chair",
        "table",
    ]) {
        if has_any(&["coin", "gem", "crystal", "gear", "pickup", "orb"]) {
            return AssetKind::Prop3D(PropAnimStyle::TurntableSpin);
        }
        if has_any(&["chest", "door", "lever", "brazier", "mimic", "crate"]) {
            return AssetKind::Prop3D(PropAnimStyle::StateSequence);
        }
        return AssetKind::Prop3D(PropAnimStyle::MultiAngleStatic);
    }

    // 7. Non-humanoid creatures & monsters
    if has_any(&[
        "wolf",
        "hound",
        "tiger",
        "horse",
        "boar",
        "quadruped",
        "bear",
        "panther",
        "stag",
    ]) && !has_any(&["humanoid", "bipedal", "anthropomorphic", "armor"])
    {
        return AssetKind::CreatureMonster(CreatureArchetype::Quadruped);
    }
    if has_any(&[
        "bat",
        "owl",
        "dragon",
        "wyvern",
        "harpy",
        "drone",
        "crow",
        "eagle",
        "flying",
    ]) && !has_any(&["knight", "humanoid", "warrior"])
    {
        return AssetKind::CreatureMonster(CreatureArchetype::WingedFlyer);
    }
    if has_any(&[
        "slime",
        "ooze",
        "jelly",
        "blob",
        "wisp",
        "floating eye",
        "jellyfish",
    ]) {
        return AssetKind::CreatureMonster(CreatureArchetype::SlimeBlob);
    }

    AssetKind::HumanoidCharacter
}

/// Parses an LLM category response token (plus original prompt context for sub-variants) into [`AssetKind`].
pub fn parse_llm_classification_token(token: &str, raw_prompt: &str) -> AssetKind {
    let t = token.trim().to_ascii_lowercase();
    let heuristic = classify_prompt_heuristic(raw_prompt);

    if t.contains("tileset") || t.contains("tile") {
        AssetKind::SeamlessTileset
    } else if t.contains("parallax") || t.contains("background") {
        AssetKind::ParallaxBackground
    } else if t.contains("ui") || t.contains("nine") || t.contains("9-slice") {
        AssetKind::UiNineSlice
    } else if t.contains("vfx") || t.contains("effect") || t.contains("flipbook") {
        match heuristic {
            AssetKind::VfxFlipbook(p) => AssetKind::VfxFlipbook(p),
            _ => AssetKind::VfxFlipbook(VfxPreset::SlashArc),
        }
    } else if t.contains("icon") || t.contains("item") || t.contains("loot") {
        AssetKind::ItemIcon2D
    } else if t.contains("prop") || t.contains("object") {
        match heuristic {
            AssetKind::Prop3D(s) => AssetKind::Prop3D(s),
            _ => AssetKind::Prop3D(PropAnimStyle::TurntableSpin),
        }
    } else if t.contains("quadruped") {
        AssetKind::CreatureMonster(CreatureArchetype::Quadruped)
    } else if t.contains("flyer") || t.contains("winged") || t.contains("flying") {
        AssetKind::CreatureMonster(CreatureArchetype::WingedFlyer)
    } else if t.contains("slime") || t.contains("blob") {
        AssetKind::CreatureMonster(CreatureArchetype::SlimeBlob)
    } else if t.contains("creature") || t.contains("monster") {
        match heuristic {
            AssetKind::CreatureMonster(a) => AssetKind::CreatureMonster(a),
            _ => AssetKind::CreatureMonster(CreatureArchetype::Quadruped),
        }
    } else if t.contains("humanoid") || t.contains("character") {
        AssetKind::HumanoidCharacter
    } else {
        heuristic
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_heuristic_asset_classifier_covers_all_7_pipelines() {
        assert_eq!(
            classify_prompt_heuristic("cyberpunk samurai warrior in neon armor"),
            AssetKind::HumanoidCharacter
        );
        assert_eq!(
            classify_prompt_heuristic("dire shadow wolf pack hunter"),
            AssetKind::CreatureMonster(CreatureArchetype::Quadruped)
        );
        assert_eq!(
            classify_prompt_heuristic("clockwork bronze owl sentinel flying"),
            AssetKind::CreatureMonster(CreatureArchetype::WingedFlyer)
        );
        assert_eq!(
            classify_prompt_heuristic("translucent toxic green slime"),
            AssetKind::CreatureMonster(CreatureArchetype::SlimeBlob)
        );
        assert_eq!(
            classify_prompt_heuristic("ornate wooden treasure chest with iron lock"),
            AssetKind::Prop3D(PropAnimStyle::StateSequence)
        );
        assert_eq!(
            classify_prompt_heuristic("glowing ruby health potion icon"),
            AssetKind::ItemIcon2D
        );
        assert_eq!(
            classify_prompt_heuristic("mossy cobblestone dungeon floor tileset"),
            AssetKind::SeamlessTileset
        );
        assert_eq!(
            classify_prompt_heuristic("misty banyan forest dusk parallax background"),
            AssetKind::ParallaxBackground
        );
        assert_eq!(
            classify_prompt_heuristic("fiery bomb explosion vfx flipbook"),
            AssetKind::VfxFlipbook(VfxPreset::Explosion)
        );
        assert_eq!(
            classify_prompt_heuristic("golden ornate 9-slice dialog box ui frame"),
            AssetKind::UiNineSlice
        );
    }

    #[test]
    fn test_humanoid_stage1_prompt_sanitizes_leg_protrusions_and_preserves_clean_prompts() {
        let clean = "nimble brass automaton hero, articulated joints, empty open hands";
        assert_eq!(
            AssetKind::HumanoidCharacter.format_stage1_prompt(clean),
            clean
        );

        let noisy = "cyber sheriff with Dual Thigh Holsters, knee spikes, and leg pouches";
        let sanitized = AssetKind::HumanoidCharacter.format_stage1_prompt(noisy);
        let lower = sanitized.to_ascii_lowercase();
        assert!(!lower.contains("holster"));
        assert!(!lower.contains("knee spikes"));
        assert!(!lower.contains("leg pouches"));
        assert!(lower.contains("sleek flush thigh plating"));
        assert!(lower.contains("smooth flush knee pads"));
    }

    #[test]
    fn test_asset_kind_clip_presets_and_defaults() {
        assert_eq!(
            AssetKind::HumanoidCharacter.default_clips_csv(),
            "walk,idle,action"
        );
        assert_eq!(
            AssetKind::CreatureMonster(CreatureArchetype::WingedFlyer).default_clips_csv(),
            "fly,idle"
        );
        assert_eq!(
            AssetKind::CreatureMonster(CreatureArchetype::SlimeBlob).default_clips_csv(),
            "slither,idle"
        );
        assert_eq!(
            AssetKind::CreatureMonster(CreatureArchetype::Quadruped).default_clips_csv(),
            "stride,idle"
        );
        assert!(!AssetKind::Prop3D(PropAnimStyle::TurntableSpin).uses_animation_clips());
        assert!(AssetKind::is_known_clip_preset("walk,idle,action"));
        assert!(AssetKind::is_known_clip_preset("fly,idle,dive_lunge,hurt,death"));
        assert!(!AssetKind::is_known_clip_preset("custom_hover,fireball"));
    }
}
