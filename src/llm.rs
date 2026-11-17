//! OpenAI-compatible localhost LLM client (LM Studio, Ollama, llama.cpp, vLLM)
//! and pipeline-aware character prompt refinement + output sanitization.

use std::io::{BufRead, BufReader};
use std::time::Duration;

use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::art_director::{
    ART_DIRECTOR_SYSTEM_PROMPT, AssetPackPlan, GamePitchRequest, generate_offline_pack_plan,
    parse_llm_asset_pack_plan,
};
use crate::assets::{AssetKind, classify_prompt_heuristic, parse_llm_classification_token};

/// System prompt engineered to produce character descriptions compatible with:
/// 1. `FLUX.2` + `PREFIX_PROMPT` / `SUFFIX_PROMPT` (strict symmetrical 45-deg A-pose, unlit albedo)
/// 2. `BiRefNet` silhouette alpha segmentation
/// 3. `Hunyuan3D-2` mesh + multiview texture reconstruction
/// 4. `Blender` anatomical distance-capsule auto-rigging (`assign_robust_distance_weights`)
pub const CHARACTER_REFINEMENT_SYSTEM_PROMPT: &str = "\
You are an expert 2D-to-3D game character concept art prompt engineer.
Your output will be injected into a master template that ALREADY specifies a strict front-orthographic A-pose, camera framing, unlit flat albedo lighting, and a solid #D3D3D3 background.

Rewrite and expand the user's raw character idea into ONE concise, comma-separated visual description paragraph (60 to 110 words) describing ONLY the character's physical appearance, clothing/armor, materials, colors, head/face details, and footwear.

STRICT PIPELINE RULES (CRITICAL FOR 3D RIGGING):
1. Bipedal humanoid proportions with clearly readable separation between arms, torso, and legs.
2. Empty open hands held away from sides — NEVER include held weapons, swords, guns, shields, staffs, or items in the hands.
3. NEVER include wide capes, flowing cloaks, long robes, or wide skirts that bridge the gap between arms and torso or obscure the gap between the legs. Any belt tabard or tail must stay narrow and clear of the limbs.
4. Sleek, flush, form-fitting hip, thigh, knee, and shin contours — NEVER include protruding thigh holsters, side hip pouches, scabbards, sheaths, quivers, tassets, hanging belt straps, flared boot cuffs, or spiked/flared knee and shin fins. Nothing may jut outward or forward from the legs.
5. Do NOT specify dynamic action poses, camera angles, dramatic shadows, rim lighting, pedestals, floors, or background scenery.
6. Output ONLY the raw comma-separated character description text. No intro, no markdown, no quotes.

Example 1:
Input: monkey warrior inspired by Hanuman
Output: cute stylized cartoon monkey warrior inspired by Lord Hanuman, vibrant fluffy golden fur, ornate engraved traditional gold mukut crown with red jewel accents, matching gold armlets on upper biceps and gold wrist cuffs, pleated saffron dhoti wrapped neatly and flush against thighs without obscuring leg separation, bare muscular chest, slender tail curving cleanly behind the body without crossing limbs, expressive heroic face, empty open hands, warm amber and saffron color tones

Example 2:
Input: futuristic space cop
Output: futuristic sci-fi space cop enforcer, sleek white and matte navy-blue reinforced ceramic modular chest and shoulder armor, tinted reflective hexagonal gold visor helmet, glowing cyan neon utility trim on shoulders and chest, flush-mounted waist belt without hanging pouches or holsters, padded dark gray compression undersuit with clear joint articulation, streamlined form-fitting thigh and knee plating with smooth flush contours, sleek magnetic boots, empty open hands";

/// Errors returned by [`LlmClient`].
#[derive(Debug, Error)]
pub enum LlmError {
    #[error("HTTP request to local LLM failed: {0}")]
    Http(#[from] reqwest::Error),
    #[error("Local LLM returned HTTP {status}: {body}")]
    ApiStatus { status: u16, body: String },
    #[error("No chat-capable models reported by {url}")]
    NoChatModels { url: String },
    #[error("Local LLM returned an empty completion response")]
    EmptyResponse,
}

/// Configuration snapshot used for a single LLM request.
#[derive(Debug, Clone)]
pub struct LlmClientConfig {
    pub base_url: String,
    pub model_override: String,
    pub timeout: Duration,
}

impl LlmClientConfig {
    pub fn normalized_base_url(&self) -> String {
        self.base_url.trim().trim_end_matches('/').to_string()
    }
}

#[derive(Debug, Deserialize)]
struct ModelsResponse {
    #[serde(default)]
    data: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    id: String,
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    temperature: f32,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
}

#[derive(Debug, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    #[serde(default)]
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Debug, Deserialize)]
struct ChatChoiceMessage {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatStreamChunk {
    #[serde(default)]
    choices: Vec<ChatStreamChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatStreamChoice {
    #[serde(default)]
    delta: ChatStreamDelta,
}

#[derive(Debug, Default, Deserialize)]
struct ChatStreamDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
}

/// Incremental state snapshot emitted during SSE token streaming.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmStreamUpdate {
    /// Whether the model is currently inside an unclosed `<think>` block or `reasoning_content`.
    pub is_thinking: bool,
    /// Total reasoning characters observed so far across `<think>` / `reasoning_content`.
    pub thinking_chars: usize,
    /// Sanitized visible prompt text accumulated so far.
    pub preview_text: String,
}

/// Stateful accumulator separating `<think>...</think>`, prefixless `...</think>`, and
/// `reasoning_content` from clean output text across arbitrary token boundaries.
#[derive(Debug, Default, Clone)]
pub struct StreamingThinkAccumulator {
    raw_content: String,
    extra_reasoning_chars: usize,
}

impl StreamingThinkAccumulator {
    pub fn push_delta(
        &mut self,
        content_delta: Option<&str>,
        reasoning_delta: Option<&str>,
    ) -> LlmStreamUpdate {
        let mut got_reasoning_field = false;
        if let Some(r) = reasoning_delta
            && !r.is_empty()
        {
            self.extra_reasoning_chars += r.chars().count();
            got_reasoning_field = true;
        }
        if let Some(c) = content_delta {
            self.raw_content.push_str(c);
        }

        let (in_unclosed_think, tag_think_chars, visible_slice) =
            inspect_streaming_thoughts(&self.raw_content);

        // Trim any partial trailing `<` tag fragment like `"<thi"` at chunk boundary,
        // and strip an unclosed leading quote during mid-stream preview so `"Output: ...` cleans smoothly.
        let safe_visible = trim_incomplete_trailing_tag(&visible_slice).trim();
        let unquoted_midstream = if safe_visible.starts_with('"') && !safe_visible.ends_with('"') {
            &safe_visible[1..]
        } else if safe_visible.starts_with('\'') && !safe_visible.ends_with('\'') {
            &safe_visible[1..]
        } else {
            safe_visible
        };
        let preview_text = sanitize_refined_prompt(unquoted_midstream);

        LlmStreamUpdate {
            is_thinking: in_unclosed_think || (got_reasoning_field && preview_text.is_empty()),
            thinking_chars: self.extra_reasoning_chars + tag_think_chars,
            preview_text,
        }
    }

    pub fn finish(&self) -> String {
        sanitize_refined_prompt(&self.raw_content)
    }
}

/// Synchronous HTTP client designed to run on background worker threads.
pub struct LlmClient {
    http: Client,
    cfg: LlmClientConfig,
}

impl LlmClient {
    pub fn new(cfg: LlmClientConfig) -> Result<Self, LlmError> {
        let http = Client::builder()
            .timeout(cfg.timeout)
            .connect_timeout(Duration::from_secs(5))
            .build()?;
        Ok(Self { http, cfg })
    }

    /// Queries `GET {base_url}/models` and returns all chat-capable model IDs
    /// (filtering out embedding and reranker models).
    pub fn list_chat_models(&self) -> Result<Vec<String>, LlmError> {
        let url = format!("{}/models", self.cfg.normalized_base_url());
        let resp = self.http.get(&url).send()?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().unwrap_or_default();
            return Err(LlmError::ApiStatus {
                status: status.as_u16(),
                body,
            });
        }

        let parsed: ModelsResponse = resp.json()?;
        let chat_models: Vec<String> = parsed
            .data
            .into_iter()
            .map(|m| m.id)
            .filter(|id| is_chat_capable_model_id(id))
            .collect();

        Ok(chat_models)
    }

    /// Resolves which model ID to send to `/chat/completions`:
    /// uses `model_override` if non-empty, otherwise queries `/models` and picks the first chat model.
    pub fn resolve_active_model(&self) -> Result<String, LlmError> {
        let explicit = self.cfg.model_override.trim();
        if !explicit.is_empty() {
            return Ok(explicit.to_string());
        }
        let models = self.list_chat_models()?;
        models.into_iter().next().ok_or_else(|| LlmError::NoChatModels {
            url: self.cfg.normalized_base_url(),
        })
    }

    /// Refines a raw user character prompt into an A-pose-safe, 3D-rigging-ready description.
    pub fn refine_character_prompt(&self, raw_prompt: &str) -> Result<String, LlmError> {
        let model = self.resolve_active_model()?;
        let url = format!("{}/chat/completions", self.cfg.normalized_base_url());

        let payload = ChatCompletionRequest {
            model: &model,
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: CHARACTER_REFINEMENT_SYSTEM_PROMPT,
                },
                ChatMessage {
                    role: "user",
                    content: raw_prompt.trim(),
                },
            ],
            temperature: 0.4,
            max_tokens: 2048,
            stream: None,
        };

        let resp = self.http.post(&url).json(&payload).send()?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().unwrap_or_default();
            return Err(LlmError::ApiStatus {
                status: status.as_u16(),
                body,
            });
        }

        let completion: ChatCompletionResponse = resp.json()?;
        let raw_content = completion
            .choices
            .into_iter()
            .find_map(|c| c.message.content)
            .unwrap_or_default();

        let cleaned = sanitize_refined_prompt(&raw_content);
        if cleaned.is_empty() {
            return Err(LlmError::EmptyResponse);
        }
        Ok(cleaned)
    }

    /// Streams refined prompt tokens via OpenAI-compatible SSE (`"stream": true`), invoking
    /// `on_update` as reasoning or visible description tokens arrive. Automatically falls back
    /// if the server returns a standard non-SSE JSON completion payload.
    pub fn refine_character_prompt_streaming<F>(
        &self,
        raw_prompt: &str,
        on_update: F,
    ) -> Result<String, LlmError>
    where
        F: FnMut(LlmStreamUpdate),
    {
        self.refine_prompt_for_kind_streaming(raw_prompt, AssetKind::HumanoidCharacter, on_update)
    }

    /// Streams category-aware prompt refinement tailored to `asset_kind` (`HumanoidCharacter`,
    /// `CreatureMonster`, `Prop3D`, `ItemIcon2D`, `SeamlessTileset`, `ParallaxBackground`, `UiNineSlice`).
    pub fn refine_prompt_for_kind_streaming<F>(
        &self,
        raw_prompt: &str,
        asset_kind: AssetKind,
        mut on_update: F,
    ) -> Result<String, LlmError>
    where
        F: FnMut(LlmStreamUpdate),
    {
        let model = self.resolve_active_model()?;
        let url = format!("{}/chat/completions", self.cfg.normalized_base_url());

        let payload = ChatCompletionRequest {
            model: &model,
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: asset_kind.llm_refinement_system_prompt(),
                },
                ChatMessage {
                    role: "user",
                    content: raw_prompt.trim(),
                },
            ],
            temperature: 0.4,
            max_tokens: 2048,
            stream: Some(true),
        };

        let resp = self.http.post(&url).json(&payload).send()?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().unwrap_or_default();
            return Err(LlmError::ApiStatus {
                status: status.as_u16(),
                body,
            });
        }

        let is_sse = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));

        if !is_sse {
            // Server returned a batch JSON body (or SSE without header); inspect lines seamlessly
            let body_text = resp.text()?;
            if body_text.trim_start().starts_with("data:") {
                return parse_sse_lines(
                    body_text.lines().map(|l| Ok(l.to_string())),
                    &mut on_update,
                );
            }
            let completion: ChatCompletionResponse =
                serde_json::from_str(&body_text).map_err(|_| LlmError::EmptyResponse)?;
            let raw_content = completion
                .choices
                .into_iter()
                .find_map(|c| c.message.content)
                .unwrap_or_default();
            let mut acc = StreamingThinkAccumulator::default();
            let upd = acc.push_delta(Some(&raw_content), None);
            on_update(upd);
            let cleaned = acc.finish();
            if cleaned.is_empty() {
                return Err(LlmError::EmptyResponse);
            }
            return Ok(cleaned);
        }

        let reader = BufReader::new(resp);
        parse_sse_lines(reader.lines(), &mut on_update)
    }

    /// Classifies `raw_prompt` into the best matching [`AssetKind`] via the local LLM,
    /// falling back gracefully to [`classify_prompt_heuristic`] when the LLM is unreachable.
    pub fn classify_asset_prompt(&self, raw_prompt: &str) -> AssetKind {
        let Ok(model) = self.resolve_active_model() else {
            return classify_prompt_heuristic(raw_prompt);
        };
        let url = format!("{}/chat/completions", self.cfg.normalized_base_url());
        let sys_prompt = "Classify the user's 2D game asset prompt into EXACTLY ONE category token from: humanoid, quadruped, flyer, slime, prop, icon, tileset, parallax, vfx, ui. Reply with ONLY that single lowercase word.";

        let payload = ChatCompletionRequest {
            model: &model,
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: sys_prompt,
                },
                ChatMessage {
                    role: "user",
                    content: raw_prompt.trim(),
                },
            ],
            temperature: 0.0,
            max_tokens: 256,
            stream: None,
        };

        let Ok(resp) = self.http.post(&url).json(&payload).send() else {
            return classify_prompt_heuristic(raw_prompt);
        };
        if !resp.status().is_success() {
            return classify_prompt_heuristic(raw_prompt);
        }
        let Ok(parsed) = resp.json::<ChatCompletionResponse>() else {
            return classify_prompt_heuristic(raw_prompt);
        };
        let raw_token = parsed
            .choices
            .into_iter()
            .find_map(|c| c.message.content)
            .unwrap_or_default();
        let cleaned = sanitize_refined_prompt(&raw_token);
        parse_llm_classification_token(&cleaned, raw_prompt)
    }

    /// Synthesizes a cohesive [`AssetPackPlan`] (Style Bible + Asset Bill of Materials) from
    /// a [`GamePitchRequest`] via the localhost LLM, falling back deterministically to
    /// [`generate_offline_pack_plan`] when the LLM is offline or returns malformed output.
    pub fn plan_asset_pack(&self, req: &GamePitchRequest) -> AssetPackPlan {
        let Ok(model) = self.resolve_active_model() else {
            return generate_offline_pack_plan(req);
        };
        let url = format!("{}/chat/completions", self.cfg.normalized_base_url());
        let target_count = match req.scope {
            crate::art_director::PackScope::GameJamStarter => 6,
            crate::art_director::PackScope::VerticalSlice => 10,
        };
        let user_prompt = format!(
            "Game Pitch: {}\nCamera Perspective: {}\nVisual Aesthetic: {}\nTarget Asset Count: {target_count} cohesive assets covering hero, enemies, tileset, parallax background, props, and HUD/VFX.",
            req.pitch.trim(),
            req.camera_mode.label(),
            req.aesthetic.label(),
        );

        let payload = ChatCompletionRequest {
            model: &model,
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: ART_DIRECTOR_SYSTEM_PROMPT,
                },
                ChatMessage {
                    role: "user",
                    content: &user_prompt,
                },
            ],
            temperature: 0.35,
            max_tokens: 3072,
            stream: None,
        };

        let Ok(resp) = self.http.post(&url).json(&payload).send() else {
            return generate_offline_pack_plan(req);
        };
        if !resp.status().is_success() {
            return generate_offline_pack_plan(req);
        }
        let Ok(parsed) = resp.json::<ChatCompletionResponse>() else {
            return generate_offline_pack_plan(req);
        };
        let raw_content = parsed
            .choices
            .into_iter()
            .find_map(|c| c.message.content)
            .unwrap_or_default();

        parse_llm_asset_pack_plan(&raw_content, req)
            .unwrap_or_else(|| generate_offline_pack_plan(req))
    }
}

fn parse_sse_lines<I, F>(lines: I, on_update: &mut F) -> Result<String, LlmError>
where
    I: Iterator<Item = std::io::Result<String>>,
    F: FnMut(LlmStreamUpdate),
{
    let mut acc = StreamingThinkAccumulator::default();

    for line_res in lines {
        let Ok(line) = line_res else {
            break;
        };
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let payload = data.trim();
        if payload == "[DONE]" {
            break;
        }
        let Ok(chunk) = serde_json::from_str::<ChatStreamChunk>(payload) else {
            continue;
        };
        for choice in chunk.choices {
            if choice.delta.content.is_some() || choice.delta.reasoning_content.is_some() {
                let upd = acc.push_delta(
                    choice.delta.content.as_deref(),
                    choice.delta.reasoning_content.as_deref(),
                );
                on_update(upd);
            }
        }
    }

    let cleaned = acc.finish();
    if cleaned.is_empty() {
        return Err(LlmError::EmptyResponse);
    }
    Ok(cleaned)
}

/// Filters out embedding/reranker models commonly loaded alongside chat models in LM Studio.
pub fn is_chat_capable_model_id(model_id: &str) -> bool {
    let lower = model_id.trim().to_ascii_lowercase();
    !lower.is_empty() && !lower.contains("embed") && !lower.contains("rerank")
}

/// Cleans raw LLM output by stripping `<think>...</think>` reasoning blocks (including template-prefixed
/// unclosed leading thoughts ending in `</think>`), markdown code fences, conversational prefixes,
/// surrounding quotes, and excess line breaks.
pub fn sanitize_refined_prompt(raw: &str) -> String {
    let mut text = strip_thinking_blocks(raw);

    // Remove markdown code fences if present
    text = text.trim().to_string();
    if let Some(rest) = text.strip_prefix("```") {
        let body = match rest.find('\n') {
            Some(nl) => &rest[nl + 1..],
            None => rest,
        };
        text = body.trim_end_matches("```").trim().to_string();
    }

    // Strip matching outer quotes before and after prefix removal
    text = strip_outer_quotes(&text);

    // Strip common conversational prefixes
    for prefix in [
        "Output:",
        "Refined Prompt:",
        "Refined prompt:",
        "Prompt:",
        "Here is the refined prompt:",
        "Here's the refined prompt:",
    ] {
        if let Some(stripped) = text.strip_prefix(prefix) {
            text = stripped.trim().to_string();
        }
    }

    text = strip_outer_quotes(&text);

    // Collapse internal newlines and multiple spaces into clean single-spaced prose
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_outer_quotes(s: &str) -> String {
    let trimmed = s.trim();
    if (trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2)
        || (trimmed.starts_with('\'') && trimmed.ends_with('\'') && trimmed.len() >= 2)
    {
        trimmed[1..trimmed.len() - 1].trim().to_string()
    } else {
        trimmed.to_string()
    }
}

fn strip_thinking_blocks(input: &str) -> String {
    let mut current = input.to_string();

    // 1. Remove paired <think>...</think> blocks (case-insensitive)
    loop {
        let lower = current.to_ascii_lowercase();
        let Some(start) = lower.find("<think>") else {
            break;
        };
        if let Some(rel_end) = lower[start + 7..].find("</think>") {
            let end = start + 7 + rel_end + 8;
            current.replace_range(start..end, " ");
        } else {
            // Unterminated <think> block: truncate from <think> onward
            current.truncate(start);
            break;
        }
    }

    // 2. Handle chat templates where `<think>` was injected in the prompt prefix so only `</think>` appears
    let lower = current.to_ascii_lowercase();
    if let Some(close_idx) = lower.find("</think>") {
        current = current[close_idx + 8..].to_string();
    }

    current
}

fn inspect_streaming_thoughts(input: &str) -> (bool, usize, String) {
    let mut visible = input.to_string();
    let mut think_chars = 0usize;
    let mut in_unclosed_think = false;

    loop {
        let lower = visible.to_ascii_lowercase();
        let Some(start) = lower.find("<think>") else {
            break;
        };
        if let Some(rel_end) = lower[start + 7..].find("</think>") {
            let inner = &visible[start + 7..start + 7 + rel_end];
            think_chars += inner.chars().count();
            let end = start + 7 + rel_end + 8;
            visible.replace_range(start..end, " ");
        } else {
            think_chars += visible[start + 7..].chars().count();
            visible.truncate(start);
            in_unclosed_think = true;
            break;
        }
    }

    // Prefixless `</think>` support (Qwen3/Gemma GGUF templates)
    let lower = visible.to_ascii_lowercase();
    if let Some(close_idx) = lower.find("</think>") {
        think_chars += visible[..close_idx].chars().count();
        visible = visible[close_idx + 8..].to_string();
    }

    (in_unclosed_think, think_chars, visible)
}

fn trim_incomplete_trailing_tag(s: &str) -> &str {
    if let Some(lt) = s.rfind('<')
        && !s[lt..].contains('>')
        && s.len() - lt <= 9
    {
        return &s[..lt];
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_chat_capable_filters_embeddings() {
        assert!(is_chat_capable_model_id("qwen/qwen3.8-27b"));
        assert!(is_chat_capable_model_id("google/gemma-4-26b-a4b-qat"));
        assert!(!is_chat_capable_model_id(
            "text-embedding-nomic-embed-text-v1.5"
        ));
        assert!(!is_chat_capable_model_id("bge-reranker-v2-m3"));
    }

    #[test]
    fn test_sanitize_strips_paired_and_prefixless_think_tags() {
        let with_tags = "<think>\nLet's make sure hands are empty and A-pose safe.\n</think>\n\n\"Refined Prompt: sleek cyber ninja, matte carbon armor, empty open hands\"";
        assert_eq!(
            sanitize_refined_prompt(with_tags),
            "sleek cyber ninja, matte carbon armor, empty open hands"
        );

        let quoted = "\"sleek cyber ninja, matte carbon armor, empty open hands\"";
        assert_eq!(
            sanitize_refined_prompt(quoted),
            "sleek cyber ninja, matte carbon armor, empty open hands"
        );

        // Prefixless `</think>` (Qwen3 GGUF style where `<think>` is in generation prompt)
        let qwen_raw = "Thinking step by step about silhouette separation...\n</think>\nOutput: armored dwarf paladin, bronze pauldrons, leather boots, empty open hands";
        assert_eq!(
            sanitize_refined_prompt(qwen_raw),
            "armored dwarf paladin, bronze pauldrons, leather boots, empty open hands"
        );
    }

    #[test]
    fn test_sanitize_strips_code_fences_and_collapses_whitespace() {
        let fenced = "```text\nchunky steampunk robot,\nriveted brass plating,\nempty open claw hands\n```";
        assert_eq!(
            sanitize_refined_prompt(fenced),
            "chunky steampunk robot, riveted brass plating, empty open claw hands"
        );
    }

    #[test]
    fn test_character_system_prompt_forbids_leg_protrusions_and_holsters() {
        let lower = CHARACTER_REFINEMENT_SYSTEM_PROMPT.to_ascii_lowercase();
        assert!(lower.contains("never include protruding thigh holsters"));
        assert!(lower.contains("form-fitting"));
        assert!(!lower.contains("holsters or small back accents are allowed"));
        assert!(!lower.contains("with compact empty holsters"));
    }
}
