//! OpenAI-compatible localhost LLM client (LM Studio, Ollama, llama.cpp, vLLM)
//! and pipeline-aware character prompt refinement + output sanitization.

use std::time::Duration;

use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use thiserror::Error;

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
2. Empty open hands held away from sides — NEVER include held weapons, swords, guns, shields, staffs, or items in the hands (holsters or small back accents are allowed if they do not cross limbs).
3. NEVER include wide capes, flowing cloaks, long robes, or wide skirts that bridge the gap between arms and torso or obscure the gap between the legs. Any belt tabard or tail must stay narrow and clear of the limbs.
4. Do NOT specify dynamic action poses, camera angles, dramatic shadows, rim lighting, pedestals, floors, or background scenery.
5. Output ONLY the raw comma-separated character description text. No intro, no markdown, no quotes.

Example 1:
Input: monkey warrior inspired by Hanuman
Output: cute stylized cartoon monkey warrior inspired by Lord Hanuman, vibrant fluffy golden fur, ornate engraved traditional gold mukut crown with red jewel accents, matching gold armlets on upper biceps and gold wrist cuffs, pleated saffron dhoti wrapped neatly at waist without obscuring leg separation, bare muscular chest, slender tail curving cleanly behind the body without crossing limbs, expressive heroic face, empty open hands, warm amber and saffron color tones

Example 2:
Input: futuristic space cop
Output: futuristic sci-fi space cop enforcer, sleek white and matte navy-blue reinforced ceramic modular armor plates, tinted reflective hexagonal gold visor helmet, glowing cyan neon utility trim on shoulders and chest, tactical utility belt with compact empty holsters, padded dark gray compression undersuit with clear joint articulation, reinforced knee and elbow guards, heavy magnetic boots, empty open hands";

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
}
