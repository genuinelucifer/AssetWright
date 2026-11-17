//! Phase 5 "Game Idea to Asset Pack" — AI Art Director, Shared Visual Style Bible,
//! resilient JSON extraction for local LLMs, and deterministic offline pack synthesis.

use serde::{Deserialize, Serialize};

use crate::assets::{AssetKind, CreatureArchetype, PropAnimStyle, VfxPreset};
use crate::config::CameraMode;
use crate::llm::sanitize_refined_prompt;
use crate::postprocess::{OutlineMode, PalettePreset, PixelArtConfig};

/// High-level visual direction presets selectable during Game Pitch intake.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AestheticPreset {
    #[default]
    HandPaintedHD,
    CrispPixelArt64,
    CelShadedToon,
    DarkGritty,
}

impl AestheticPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::HandPaintedHD => "HD Hand-Painted (256px)",
            Self::CrispPixelArt64 => "Crisp 64×64 Pixel Art",
            Self::CelShadedToon => "Cel-Shaded Toon / Anime",
            Self::DarkGritty => "Dark Gritty Atmospheric",
        }
    }
}

/// Scope of the proposed Asset Bill of Materials.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PackScope {
    /// ~6 core assets covering a complete playable jam loop (Hero, Enemy, Tileset, Parallax, Prop, Icon/UI).
    #[default]
    GameJamStarter,
    /// ~10 assets for a richer vertical slice (+2nd Enemy, 2nd Prop, VFX Flipbook, 9-Slice UI Frame).
    VerticalSlice,
}

impl PackScope {
    pub fn label(self) -> &'static str {
        match self {
            Self::GameJamStarter => "Game Jam Starter (6 Assets)",
            Self::VerticalSlice => "Vertical Slice (10 Assets)",
        }
    }
}

/// User pitch & high-level constraints fed into the AI Art Director.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct GamePitchRequest {
    pub pitch: String,
    pub camera_mode: CameraMode,
    pub aesthetic: AestheticPreset,
    pub scope: PackScope,
}

impl Default for GamePitchRequest {
    fn default() -> Self {
        Self {
            pitch: String::new(),
            camera_mode: CameraMode::Side,
            aesthetic: AestheticPreset::CrispPixelArt64,
            scope: PackScope::GameJamStarter,
        }
    }
}

/// Shared Visual Style Bible persisted inside `<project_dir>/assetwright.json` so every asset
/// in the project shares a cohesive color palette, art direction, camera angle, and world scale.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct StyleBible {
    pub enabled: bool,
    /// `8–16` `#RRGGBB` hex colors (hero primary, accents, environment neutrals, hazard, collectible).
    pub palette_hex: Vec<String>,
    /// Shared style/brushwork/material tokens injected into Stage 1 prompts across the project.
    pub art_direction_tokens: String,
    pub lighting_rules: String,
    pub camera_mode: CameraMode,
    pub aesthetic: AestheticPreset,
    pub hero_frame_px: u32,
    pub enemy_frame_px: u32,
    pub tile_px: u32,
    pub prop_px: u32,
    /// Snap generated sprite sheets to `palette_hex` in perceptual Oklab space during Stage 3.
    pub lock_palette_postprocess: bool,
}

impl Default for StyleBible {
    fn default() -> Self {
        Self {
            enabled: false,
            palette_hex: vec![
                "#1f2430".to_string(),
                "#3c4a63".to_string(),
                "#7a8ca8".to_string(),
                "#e6d6b8".to_string(),
                "#d97b38".to_string(),
                "#f2c14e".to_string(),
                "#4ecdc4".to_string(),
                "#e84855".to_string(),
            ],
            art_direction_tokens:
                "cohesive stylized 2D indie game art, bold readable shapes, crisp material separation"
                    .to_string(),
            lighting_rules: "even diffused studio lighting, high silhouette contrast against background"
                .to_string(),
            camera_mode: CameraMode::Side,
            aesthetic: AestheticPreset::HandPaintedHD,
            hero_frame_px: 128,
            enemy_frame_px: 96,
            tile_px: 64,
            prop_px: 64,
            lock_palette_postprocess: false,
        }
    }
}

impl StyleBible {
    /// Decorates an asset's prompt with the project's shared art direction tokens when `enabled`.
    pub fn decorate_prompt(&self, base_prompt: &str) -> String {
        let base = base_prompt.trim();
        let tokens = self.art_direction_tokens.trim();
        if !self.enabled || tokens.is_empty() || base.is_empty() {
            return base.to_string();
        }
        format!("{base}, {tokens}")
    }

    /// Derives default [`PixelArtConfig`] for an asset given this Style Bible.
    pub fn build_pixel_art_config(&self, target_px: u32) -> PixelArtConfig {
        let is_pixel = self.aesthetic == AestheticPreset::CrispPixelArt64;
        let enabled = is_pixel || self.lock_palette_postprocess;
        let palette = if self.lock_palette_postprocess && !self.palette_hex.is_empty() {
            PalettePreset::CustomHex(self.palette_hex.clone())
        } else if is_pixel {
            PalettePreset::Endesga32
        } else {
            PalettePreset::FullColor
        };
        let outline = match self.aesthetic {
            AestheticPreset::CrispPixelArt64 | AestheticPreset::CelShadedToon => {
                OutlineMode::AdaptiveDark1px
            }
            _ => OutlineMode::None,
        };
        PixelArtConfig {
            enabled,
            target_frame_px: target_px,
            alpha_threshold: 112,
            palette,
            outline,
        }
    }
}

/// Single editable row in the AI Art Director's proposed Asset Bill of Materials.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct PlannedAssetRow {
    pub queued: bool,
    pub name: String,
    pub asset_kind: AssetKind,
    pub prompt: String,
    pub frame_size: u32,
}

impl Default for PlannedAssetRow {
    fn default() -> Self {
        Self {
            queued: true,
            name: "Main Hero".to_string(),
            asset_kind: AssetKind::HumanoidCharacter,
            prompt: String::new(),
            frame_size: 128,
        }
    }
}

/// Complete output produced by the AI Art Director from a [`GamePitchRequest`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AssetPackPlan {
    pub project_title: String,
    pub style_bible: StyleBible,
    pub assets: Vec<PlannedAssetRow>,
}

/// System prompt instructing the localhost LLM to act as a 2D Game Art Director and return JSON.
pub const ART_DIRECTOR_SYSTEM_PROMPT: &str = "\
You are a senior 2D indie game Art Director. Given the user's game idea and technical constraints, design a cohesive Visual Style Bible and an Asset Bill of Materials as a SINGLE valid JSON object (no markdown commentary outside JSON).

Required JSON schema:
{
  \"project_title\": \"Short catchy 2-4 word game title\",
  \"palette_hex\": [\"#1a1c2c\", \"#3b5dc9\", \"#41a6f6\", \"#73eff7\", \"#f4f4f4\", \"#ffcd75\", \"#ef7d57\", \"#b13e53\"],
  \"art_direction_tokens\": \"comma-separated shared visual style, brushwork, and material rules (15-30 words)\",
  \"lighting_rules\": \"short lighting consistency rule\",
  \"assets\": [
    {
      \"name\": \"Asset Display Name\",
      \"kind\": \"humanoid | quadruped | flyer | slime | prop_spin | prop_states | icon | tileset | parallax | vfx_slash | vfx_explosion | ui_nine_slice\",
      \"prompt\": \"Detailed visual description following rigging/silhouette rules (humanoids must have empty open hands, no wide capes, and sleek form-fitting legs without protruding thigh holsters, side pouches, scabbards, tassets, or knee spikes)\"
    }
  ]
}";

#[derive(Debug, Deserialize)]
struct RawLlmPackResponse {
    #[serde(default)]
    project_title: String,
    #[serde(default)]
    palette_hex: Vec<String>,
    #[serde(default)]
    art_direction_tokens: String,
    #[serde(default)]
    lighting_rules: String,
    #[serde(default)]
    assets: Vec<RawLlmAssetItem>,
}

#[derive(Debug, Deserialize)]
struct RawLlmAssetItem {
    #[serde(default)]
    name: String,
    #[serde(default)]
    kind: String,
    #[serde(default)]
    prompt: String,
}

/// Extracts the outermost balanced `{ ... }` JSON object from raw LLM output (even if wrapped in
/// `<think>...</think>`, markdown ` ```json ` fences, or conversational prose) and converts it into
/// a strongly typed [`AssetPackPlan`].
pub fn parse_llm_asset_pack_plan(raw_llm_text: &str, req: &GamePitchRequest) -> Option<AssetPackPlan> {
    let stripped_think = sanitize_keep_newlines_without_think(raw_llm_text);
    let json_slice = extract_balanced_json_object(&stripped_think)?;
    let parsed: RawLlmPackResponse = serde_json::from_str(json_slice).ok()?;
    if parsed.assets.is_empty() {
        return None;
    }

    let mut base_bible = build_default_bible_for_request(req);
    let valid_hexes: Vec<String> = parsed
        .palette_hex
        .into_iter()
        .filter(|h| crate::postprocess::parse_hex_color(h).is_some())
        .map(|h| {
            let clean = h.trim().trim_start_matches('#').to_ascii_lowercase();
            format!("#{clean}")
        })
        .collect();
    if valid_hexes.len() >= 4 {
        base_bible.palette_hex = valid_hexes;
    }
    if !parsed.art_direction_tokens.trim().is_empty() {
        base_bible.art_direction_tokens = sanitize_refined_prompt(&parsed.art_direction_tokens);
    }
    if !parsed.lighting_rules.trim().is_empty() {
        base_bible.lighting_rules = sanitize_refined_prompt(&parsed.lighting_rules);
    }

    let mut rows = Vec::with_capacity(parsed.assets.len());
    for item in parsed.assets {
        if item.prompt.trim().is_empty() {
            continue;
        }
        let kind = map_pack_kind_token(&item.kind, &item.prompt);
        let frame_size = default_frame_size_for_kind(kind, &base_bible);
        let name = if item.name.trim().is_empty() {
            kind.label().to_string()
        } else {
            item.name.trim().to_string()
        };
        rows.push(PlannedAssetRow {
            queued: true,
            name,
            asset_kind: kind,
            prompt: sanitize_refined_prompt(&item.prompt),
            frame_size,
        });
    }

    if rows.is_empty() {
        return None;
    }

    let project_title = if parsed.project_title.trim().is_empty() {
        derive_title_from_pitch(&req.pitch)
    } else {
        parsed.project_title.trim().to_string()
    };

    Some(AssetPackPlan {
        project_title,
        style_bible: base_bible,
        assets: rows,
    })
}

/// Deterministic offline Art Director fallback that synthesizes a theme-aware [`AssetPackPlan`]
/// directly from the user's game pitch when no localhost LLM server is running.
pub fn generate_offline_pack_plan(req: &GamePitchRequest) -> AssetPackPlan {
    let pitch = if req.pitch.trim().is_empty() {
        "stylized fantasy adventure platformer"
    } else {
        req.pitch.trim()
    };
    let lower = pitch.to_ascii_lowercase();
    let bible = build_default_bible_for_request(req);
    let title = derive_title_from_pitch(pitch);

    let (hero_desc, enemy_desc, enemy_kind, tile_desc, bg_desc, prop_desc, icon_desc) =
        if lower.contains("cyber") || lower.contains("neon") || lower.contains("sci-fi") || lower.contains("robo") {
            (
                format!("agile cyberpunk courier protagonist inspired by '{pitch}', matte carbon-white modular chest armor, glowing cyan visor, streamlined form-fitting leg plating without holsters, articulated joints, empty open hands"),
                format!("autonomous hovering neon security drone enemy for '{pitch}', twin thrusters, crimson scanner lens"),
                AssetKind::CreatureMonster(CreatureArchetype::WingedFlyer),
                format!("wet rain-slicked cybernetic alloy grating and neon trim platform tileset for '{pitch}'"),
                format!("towering neon megacity skyline at rainy midnight with distant holographic spires for '{pitch}'"),
                format!("glowing cyan data-core energy cell pickup for '{pitch}'"),
                format!("compact neon plasma battery med-injector icon for '{pitch}'"),
            )
        } else if lower.contains("clockwork") || lower.contains("brass") || lower.contains("steampunk") {
            (
                format!("nimble brass-and-ivory clockwork automaton hero for '{pitch}', engraved filigree chestplate, articulated gear joints, empty open hands"),
                format!("corrupted bronze mechanical owl sentinel enemy for '{pitch}', spread brass wings, glowing amber eyes"),
                AssetKind::CreatureMonster(CreatureArchetype::WingedFlyer),
                format!("carved sandstone archways inlaid with tarnished brass gears tileset for '{pitch}'"),
                format!("floating clockwork sky-citadel domes above golden dusk clouds for '{pitch}'"),
                format!("glowing cyan-cored ornate brass aether gear collectible for '{pitch}'"),
                format!("ornate brass heart-cog health emblem icon for '{pitch}'"),
            )
        } else {
            (
                format!("heroic adventurer protagonist for '{pitch}', layered leather and bronze tunic, sturdy boots, clear limb separation, empty open hands"),
                format!("fierce corrupted forest slime monster for '{pitch}', glowing core, translucent gelatinous silhouette"),
                AssetKind::CreatureMonster(CreatureArchetype::SlimeBlob),
                format!("mossy carved ancient stone dungeon and overgrown roots tileset for '{pitch}'"),
                format!("misty enchanted ruins and distant mountain silhouettes at twilight for '{pitch}'"),
                format!("glowing enchanted golden relic crystal collectible for '{pitch}'"),
                format!("crystalline ruby healing potion flask icon for '{pitch}'"),
            )
        };

    let mut assets = vec![
        PlannedAssetRow {
            queued: true,
            name: "Main Hero".to_string(),
            asset_kind: AssetKind::HumanoidCharacter,
            prompt: hero_desc,
            frame_size: bible.hero_frame_px,
        },
        PlannedAssetRow {
            queued: true,
            name: "Primary Enemy".to_string(),
            asset_kind: enemy_kind,
            prompt: enemy_desc,
            frame_size: bible.enemy_frame_px,
        },
        PlannedAssetRow {
            queued: true,
            name: "World Tileset".to_string(),
            asset_kind: AssetKind::SeamlessTileset,
            prompt: tile_desc,
            frame_size: bible.tile_px,
        },
        PlannedAssetRow {
            queued: true,
            name: "Environment Parallax".to_string(),
            asset_kind: AssetKind::ParallaxBackground,
            prompt: bg_desc,
            frame_size: 256,
        },
        PlannedAssetRow {
            queued: true,
            name: "Collectible Pickup".to_string(),
            asset_kind: AssetKind::Prop3D(PropAnimStyle::TurntableSpin),
            prompt: prop_desc,
            frame_size: bible.prop_px,
        },
        PlannedAssetRow {
            queued: true,
            name: "HUD Health Icon".to_string(),
            asset_kind: AssetKind::ItemIcon2D,
            prompt: icon_desc,
            frame_size: 128,
        },
    ];

    if req.scope == PackScope::VerticalSlice {
        assets.push(PlannedAssetRow {
            queued: true,
            name: "Hunter Beast".to_string(),
            asset_kind: AssetKind::CreatureMonster(CreatureArchetype::Quadruped),
            prompt: format!("armored four-legged prowler beast enemy for '{pitch}', distinct legs, glowing eyes"),
            frame_size: bible.enemy_frame_px,
        });
        assets.push(PlannedAssetRow {
            queued: true,
            name: "Treasure Chest".to_string(),
            asset_kind: AssetKind::Prop3D(PropAnimStyle::StateSequence),
            prompt: format!("ornate interactive treasure chest prop for '{pitch}', reinforced trim and lock"),
            frame_size: bible.prop_px,
        });
        assets.push(PlannedAssetRow {
            queued: true,
            name: "Combat Slash VFX".to_string(),
            asset_kind: AssetKind::VfxFlipbook(VfxPreset::SlashArc),
            prompt: format!("stylized glowing melee slash arc effect for '{pitch}'"),
            frame_size: bible.hero_frame_px,
        });
        assets.push(PlannedAssetRow {
            queued: true,
            name: "Dialogue UI Frame".to_string(),
            asset_kind: AssetKind::UiNineSlice,
            prompt: format!("symmetrical ornate 9-slice HUD dialogue frame matching '{pitch}'"),
            frame_size: 128,
        });
    }

    AssetPackPlan {
        project_title: title,
        style_bible: bible,
        assets,
    }
}

fn build_default_bible_for_request(req: &GamePitchRequest) -> StyleBible {
    let lower = req.pitch.to_ascii_lowercase();
    let palette_hex = if lower.contains("cyber") || lower.contains("neon") {
        vec![
            "#0d0f1c", "#1d2642", "#3a506b", "#e0fbfc", "#00f5d4", "#00bbf9", "#f15bb5", "#fee440",
        ]
    } else if lower.contains("clockwork") || lower.contains("brass") || lower.contains("desert") {
        vec![
            "#1e1815", "#4a3728", "#8c6239", "#d9ae61", "#f4e1b6", "#38b6ff", "#e05a47", "#5c7a58",
        ]
    } else if req.aesthetic == AestheticPreset::DarkGritty {
        vec![
            "#121116", "#292734", "#4f4a5e", "#8e889e", "#d6cfc2", "#9e2a2b", "#e09f3e", "#4a6b5d",
        ]
    } else {
        vec![
            "#1a1c2c", "#333c57", "#566c86", "#94b0c2", "#f4f4f4", "#ffcd75", "#ef7d57", "#38b764",
        ]
    }
    .into_iter()
    .map(ToString::to_string)
    .collect();

    let (hero_px, enemy_px, tile_px, prop_px, tokens, lock_pal) = match req.aesthetic {
        AestheticPreset::CrispPixelArt64 => (
            64,
            48,
            32,
            32,
            "clean readable 2D indie pixel-art-ready proportions, bold chunky shapes, crisp color blocking",
            true,
        ),
        AestheticPreset::CelShadedToon => (
            128,
            96,
            64,
            64,
            "vibrant cel-shaded hand-drawn 2D toon aesthetic, clean ink-like silhouette separation, flat color planes",
            false,
        ),
        AestheticPreset::DarkGritty => (
            128,
            128,
            64,
            64,
            "dark atmospheric weathered fantasy game art, worn metallic and stone textures, muted moody tones",
            false,
        ),
        AestheticPreset::HandPaintedHD => (
            256,
            192,
            128,
            128,
            "polished stylized HD hand-painted 2D game art, rich painterly material detail, readable silhouette",
            false,
        ),
    };

    StyleBible {
        enabled: true,
        palette_hex,
        art_direction_tokens: tokens.to_string(),
        lighting_rules: "flat unlit studio albedo on characters/props, consistent top-left key light in 2D scene".to_string(),
        camera_mode: req.camera_mode,
        aesthetic: req.aesthetic,
        hero_frame_px: hero_px,
        enemy_frame_px: enemy_px,
        tile_px,
        prop_px,
        lock_palette_postprocess: lock_pal,
    }
}

fn default_frame_size_for_kind(kind: AssetKind, bible: &StyleBible) -> u32 {
    match kind {
        AssetKind::HumanoidCharacter => bible.hero_frame_px,
        AssetKind::CreatureMonster(_) => bible.enemy_frame_px,
        AssetKind::SeamlessTileset => bible.tile_px,
        AssetKind::Prop3D(_) => bible.prop_px,
        AssetKind::ParallaxBackground => 256,
        _ => 128,
    }
}

fn map_pack_kind_token(kind_tok: &str, prompt: &str) -> AssetKind {
    let k = kind_tok.trim().to_ascii_lowercase();
    match k.as_str() {
        "humanoid" | "hero" | "character" => AssetKind::HumanoidCharacter,
        "quadruped" => AssetKind::CreatureMonster(CreatureArchetype::Quadruped),
        "flyer" | "flying" => AssetKind::CreatureMonster(CreatureArchetype::WingedFlyer),
        "slime" | "blob" => AssetKind::CreatureMonster(CreatureArchetype::SlimeBlob),
        "prop_spin" | "pickup" => AssetKind::Prop3D(PropAnimStyle::TurntableSpin),
        "prop_states" | "prop" => AssetKind::Prop3D(PropAnimStyle::StateSequence),
        "icon" | "item" => AssetKind::ItemIcon2D,
        "tileset" | "tile" => AssetKind::SeamlessTileset,
        "parallax" | "background" => AssetKind::ParallaxBackground,
        "vfx_explosion" => AssetKind::VfxFlipbook(VfxPreset::Explosion),
        "vfx_slash" | "vfx" => AssetKind::VfxFlipbook(VfxPreset::SlashArc),
        "ui_nine_slice" | "ui" => AssetKind::UiNineSlice,
        _ => crate::assets::parse_llm_classification_token(kind_tok, prompt),
    }
}

fn derive_title_from_pitch(pitch: &str) -> String {
    let stop = [
        "a", "an", "the", "in", "of", "with", "and", "where", "set", "game", "2d", "about", "for",
    ];
    let words: Vec<String> = pitch
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 3)
        .filter(|w| !stop.contains(&w.to_ascii_lowercase().as_str()))
        .take(3)
        .map(|w| {
            let mut chs = w.chars();
            match chs.next() {
                Some(first) => {
                    format!("{}{}", first.to_ascii_uppercase(), chs.as_str().to_ascii_lowercase())
                }
                None => String::new(),
            }
        })
        .collect();

    if words.is_empty() {
        "AssetWright Game Pack".to_string()
    } else {
        words.join(" ")
    }
}

fn sanitize_keep_newlines_without_think(raw: &str) -> String {
    let mut cur = raw.to_string();
    loop {
        let lower = cur.to_ascii_lowercase();
        let Some(s) = lower.find("<think>") else {
            break;
        };
        if let Some(rel) = lower[s + 7..].find("</think>") {
            cur.replace_range(s..s + 7 + rel + 8, "");
        } else {
            cur.truncate(s);
            break;
        }
    }
    let lower = cur.to_ascii_lowercase();
    if let Some(close) = lower.find("</think>") {
        cur = cur[close + 8..].to_string();
    }
    cur
}

/// Finds the first balanced `{ ... }` JSON object inside `s`, respecting string quotes and escapes.
pub fn extract_balanced_json_object(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;

    for (rel_idx, ch) in s[start..].char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
        } else if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(&s[start..start + rel_idx + 1]);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_and_parse_llm_pack_json_with_think_and_fences() {
        let raw = r##"<think>
Let's create a cohesive Mughal clockwork palette and 3 assets.
</think>
Here is your asset pack plan:
```json
{
  "project_title": "Clockwork Citadel",
  "palette_hex": ["#1e1815", "#4a3728", "#d9ae61", "#38b6ff"],
  "art_direction_tokens": "engraved brass filigree, warm ivory highlights",
  "lighting_rules": "flat studio albedo",
  "assets": [
    {"name": "Brass Courier", "kind": "humanoid", "prompt": "agile brass automaton courier, empty open hands"},
    {"name": "Citadel Stone", "kind": "tileset", "prompt": "sandstone blocks with brass gears"}
  ]
}
```
Hope this helps!"##;

        let req = GamePitchRequest {
            pitch: "clockwork citadel platformer".to_string(),
            camera_mode: CameraMode::Side,
            aesthetic: AestheticPreset::CrispPixelArt64,
            scope: PackScope::GameJamStarter,
        };
        let plan = parse_llm_asset_pack_plan(raw, &req).expect("parse LLM pack JSON");
        assert_eq!(plan.project_title, "Clockwork Citadel");
        assert_eq!(plan.style_bible.palette_hex.len(), 4);
        assert_eq!(plan.assets.len(), 2);
        assert_eq!(plan.assets[0].asset_kind, AssetKind::HumanoidCharacter);
        assert_eq!(plan.assets[1].asset_kind, AssetKind::SeamlessTileset);
    }

    #[test]
    fn test_offline_pack_planner_generates_complete_kit() {
        let req = GamePitchRequest {
            pitch: "A cozy cyberpunk rooftop courier platformer".to_string(),
            camera_mode: CameraMode::Side,
            aesthetic: AestheticPreset::CrispPixelArt64,
            scope: PackScope::VerticalSlice,
        };
        let plan = generate_offline_pack_plan(&req);
        assert_eq!(plan.assets.len(), 10);
        assert!(plan.style_bible.enabled);
        assert!(plan.style_bible.lock_palette_postprocess);
    }
}
