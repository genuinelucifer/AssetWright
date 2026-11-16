//! Byte-chunk `\r` + `\n` subprocess stream parser for Python `tqdm`, HuggingFace Hub,
//! `diffusers`, and structured `[PROGRESS] {json}` markers (`tqdm_bridge` prototype).

use std::io::Read;

use serde::{Deserialize, Serialize};

/// Structured progress metrics extracted from either a `[PROGRESS] {...}` JSON line
/// or a standard `tqdm` carriage-return progress bar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgressMetrics {
    pub label: String,
    /// Normalized completion fraction in `0.0..=1.0`.
    pub fraction: f32,
    pub current: Option<u64>,
    pub total: Option<u64>,
    pub rate: Option<String>,
    pub eta: Option<String>,
}

impl ProgressMetrics {
    /// Formats a compact human-readable badge for the `egui` stepper row
    /// (e.g. `"50% (14/28) • ETA 00:08"`).
    pub fn compact_badge(&self) -> String {
        let pct = (self.fraction.clamp(0.0, 1.0) * 100.0).round() as u32;
        let mut out = match (self.current, self.total) {
            (Some(c), Some(t)) if t > 0 => format!("{pct}% ({c}/{t})"),
            _ => format!("{pct}%"),
        };
        if !self.label.is_empty() {
            out = format!("{} — {out}", self.label);
        }
        if let Some(ref eta) = self.eta
            && !eta.is_empty()
            && eta != "?"
        {
            out.push_str(&format!(" • ETA {eta}"));
        }
        out
    }
}

/// Events emitted by [`read_progress_and_lines`] while consuming a child `stdout` or `stderr` pipe.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamSegment {
    /// Ephemeral or structured progress update (drives UI progress bars without spamming logs).
    Progress(ProgressMetrics),
    /// Standard newline-terminated console output line.
    Line(String),
}

#[derive(Debug, Deserialize)]
struct StructuredProgressPayload {
    #[serde(default)]
    label: String,
    #[serde(default)]
    stage: String,
    #[serde(default)]
    percent: Option<f32>,
    #[serde(default)]
    fraction: Option<f32>,
    #[serde(default)]
    current: Option<u64>,
    #[serde(default)]
    step: Option<u64>,
    #[serde(default)]
    total: Option<u64>,
    #[serde(default)]
    rate: Option<String>,
    #[serde(default)]
    eta: Option<String>,
}

/// Reads `reader` in raw byte chunks, splitting on **both** `\r` and `\n` (and inspecting
/// flushed leading-`\r` `tqdm` frames at chunk boundaries) so progress updates arrive immediately
/// without waiting for the next step or trailing newline, while preserving `\r\n` CRLF log lines.
pub fn read_progress_and_lines<R, F>(mut reader: R, mut on_segment: F)
where
    R: Read,
    F: FnMut(StreamSegment),
{
    let mut chunk = [0u8; 1024];
    let mut pending = Vec::with_capacity(512);
    let mut cr_held_line: Option<String> = None;

    loop {
        let n = match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        };

        for &b in &chunk[..n] {
            if b == b'\r' {
                cr_held_line = flush_cr_segment(&mut pending, &mut on_segment);
            } else if b == b'\n' {
                if pending.is_empty() {
                    if let Some(held) = cr_held_line.take() {
                        on_segment(StreamSegment::Line(held));
                    }
                } else {
                    cr_held_line = None;
                    flush_lf_segment(&mut pending, &mut on_segment);
                }
            } else {
                // Non-newline byte after `\r` means terminal cursor rewound to overwrite `cr_held_line`
                cr_held_line = None;
                pending.push(b);
            }
        }

        // Python's `tqdm` writes `\r<bar>[elapsed<eta, rate]` and flushes *without* a trailing `\r`.
        // If `pending` currently holds a complete flushed `tqdm` frame ending in `]`, emit it now!
        if !pending.is_empty() {
            let preview = strip_ansi_escapes(&String::from_utf8_lossy(&pending));
            let trimmed = preview.trim();
            if trimmed.ends_with(']')
                && let Some(metrics) = parse_tqdm_line(trimmed)
            {
                pending.clear();
                on_segment(StreamSegment::Progress(metrics));
            }
        }
    }

    if !pending.is_empty() {
        flush_lf_segment(&mut pending, &mut on_segment);
    } else if let Some(held) = cr_held_line.take() {
        on_segment(StreamSegment::Line(held));
    }
}

fn flush_cr_segment<F>(buf: &mut Vec<u8>, on_segment: &mut F) -> Option<String>
where
    F: FnMut(StreamSegment),
{
    let raw = String::from_utf8_lossy(buf);
    let cleaned = strip_ansi_escapes(&raw);
    let trimmed = cleaned.trim();
    buf.clear();

    if trimmed.is_empty() {
        return None;
    }
    if let Some(json_str) = trimmed.strip_prefix("[PROGRESS]")
        && let Some(metrics) = parse_structured_progress(json_str.trim())
    {
        on_segment(StreamSegment::Progress(metrics));
        return None;
    }
    if let Some(metrics) = parse_tqdm_line(trimmed) {
        on_segment(StreamSegment::Progress(metrics));
        return None;
    }
    // Hold in case the very next byte is `\n` (`\r\n` CRLF line ending)
    Some(trimmed.to_string())
}

fn flush_lf_segment<F>(buf: &mut Vec<u8>, on_segment: &mut F)
where
    F: FnMut(StreamSegment),
{
    let raw = String::from_utf8_lossy(buf);
    let cleaned = strip_ansi_escapes(&raw);
    let trimmed = cleaned.trim();
    buf.clear();

    if trimmed.is_empty() {
        return;
    }
    if let Some(json_str) = trimmed.strip_prefix("[PROGRESS]")
        && let Some(metrics) = parse_structured_progress(json_str.trim())
    {
        on_segment(StreamSegment::Progress(metrics));
        return;
    }
    if let Some(metrics) = parse_tqdm_line(trimmed) {
        on_segment(StreamSegment::Progress(metrics));
        return;
    }
    on_segment(StreamSegment::Line(trimmed.to_string()));
}

/// Parses `[PROGRESS] {"label":"Denoising","step":14,"total":28}` markers.
pub fn parse_structured_progress(json_str: &str) -> Option<ProgressMetrics> {
    let parsed: StructuredProgressPayload = serde_json::from_str(json_str).ok()?;
    let current = parsed.current.or(parsed.step);
    let total = parsed.total;

    let fraction = if let Some(f) = parsed.fraction {
        f.clamp(0.0, 1.0)
    } else if let Some(pct) = parsed.percent {
        (pct / 100.0).clamp(0.0, 1.0)
    } else if let (Some(c), Some(t)) = (current, total)
        && t > 0
    {
        (c as f32 / t as f32).clamp(0.0, 1.0)
    } else {
        return None;
    };

    let label = if !parsed.label.trim().is_empty() {
        parsed.label.trim().to_string()
    } else {
        parsed.stage.trim().to_string()
    };

    Some(ProgressMetrics {
        label,
        fraction,
        current,
        total,
        rate: parsed.rate,
        eta: parsed.eta,
    })
}

/// Parses standard Python `tqdm` lines such as:
/// - `"Downloading shards:  50%|█████     | 2/4 [00:05<00:05,  2.51s/it]"`
/// - `" 50%|█████     | 14/28 [00:08<00:08,  1.72it/s]"`
pub fn parse_tqdm_line(line: &str) -> Option<ProgressMetrics> {
    let pipe_first = line.find("|")?;
    let left = &line[..pipe_first];
    let pct_pos = left.rfind('%')?;

    // Extract digits immediately preceding `%`
    let before_pct = left[..pct_pos].trim_end();
    let num_start = before_pct
        .rfind(|c: char| !c.is_ascii_digit() && c != '.')
        .map(|idx| idx + 1)
        .unwrap_or(0);
    let pct_val: f32 = before_pct[num_start..].parse().ok()?;
    if !(0.0..=100.0).contains(&pct_val) {
        return None;
    }

    let raw_prefix = before_pct[..num_start].trim().trim_end_matches(':').trim();
    let label = raw_prefix.to_string();

    // Find closing `|` of the visual bar: `|<bar>| 14/28 [elapsed<eta, rate]`
    let after_first_pipe = &line[pipe_first + 1..];
    let pipe_second_rel = after_first_pipe.find('|')?;
    let right = after_first_pipe[pipe_second_rel + 1..].trim();

    let mut current = None;
    let mut total = None;
    let mut eta = None;
    let mut rate = None;

    // Parse optional `current/total` token before `[`
    let (counts_part, bracket_part) = match right.find('[') {
        Some(b_idx) => (right[..b_idx].trim(), Some(&right[b_idx + 1..])),
        None => (right, None),
    };

    if let Some((c_str, t_str)) = counts_part.split_once('/') {
        current = parse_leading_u64(c_str.trim());
        total = parse_leading_u64(t_str.trim());
    }

    if let Some(in_brackets) = bracket_part {
        let inner = in_brackets
            .split(']')
            .next()
            .unwrap_or(in_brackets)
            .trim();
        let mut parts = inner.split(',');
        if let Some(times) = parts.next()
            && let Some((_elapsed, rem)) = times.split_once('<')
        {
            let rem_t = rem.trim();
            if !rem_t.is_empty() {
                eta = Some(rem_t.to_string());
            }
        }
        if let Some(r_part) = parts.next() {
            let rt = r_part.trim();
            if !rt.is_empty() {
                rate = Some(rt.to_string());
            }
        }
    }

    let fraction = if let (Some(c), Some(t)) = (current, total)
        && t > 0
    {
        (c as f32 / t as f32).clamp(0.0, 1.0)
    } else {
        (pct_val / 100.0).clamp(0.0, 1.0)
    };

    Some(ProgressMetrics {
        label,
        fraction,
        current,
        total,
        rate,
        eta,
    })
}

fn parse_leading_u64(s: &str) -> Option<u64> {
    let digits: String = s.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

/// Strips ANSI CSI escape sequences (`\x1b[...<letter>`) commonly emitted by colored `tqdm` bars.
pub fn strip_ansi_escapes(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            if chars.peek() == Some(&'[') {
                let _ = chars.next();
                while let Some(&c) = chars.peek() {
                    let _ = chars.next();
                    if ('@'..='~').contains(&c) {
                        break;
                    }
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_parse_tqdm_and_huggingface_lines() {
        let hf = "Downloading shards:  50%|█████     | 2/4 [00:05<00:06,  2.51s/it]";
        let m = parse_tqdm_line(hf).expect("parse hf tqdm");
        assert_eq!(m.label, "Downloading shards");
        assert_eq!(m.current, Some(2));
        assert_eq!(m.total, Some(4));
        assert!((m.fraction - 0.5).abs() < 1e-4);
        assert_eq!(m.eta.as_deref(), Some("00:06"));
        assert_eq!(m.rate.as_deref(), Some("2.51s/it"));

        let denoise = " 25%|██▌       | 7/28 [00:04<00:12,  1.72it/s]";
        let m2 = parse_tqdm_line(denoise).expect("parse diffusers tqdm");
        assert_eq!(m2.label, "");
        assert_eq!(m2.current, Some(7));
        assert_eq!(m2.total, Some(28));
        assert!((m2.fraction - 0.25).abs() < 1e-4);
    }

    #[test]
    fn test_read_progress_and_lines_splits_cr_without_waiting_for_lf() {
        let raw_stream = concat!(
            "[STAGE] Loading FLUX.2...\n",
            "\r 25%|██▌       | 7/28 [00:03<00:09, 2.10it/s]",
            "\r 50%|█████     | 14/28 [00:06<00:06, 2.15it/s]",
            "\r100%|██████████| 28/28 [00:12<00:00, 2.20it/s]\n",
            "[PROGRESS] {\"label\":\"BiRefNet\",\"current\":1,\"total\":1}\n",
            "[OUTPUT] /tmp/character_rgba.png\r\n"
        );

        let mut events = Vec::new();
        read_progress_and_lines(Cursor::new(raw_stream.as_bytes()), |seg| {
            events.push(seg);
        });

        assert_eq!(events.len(), 6);
        assert_eq!(
            events[0],
            StreamSegment::Line("[STAGE] Loading FLUX.2...".to_string())
        );
        assert!(matches!(
            events[1],
            StreamSegment::Progress(ref p) if p.current == Some(7) && p.total == Some(28)
        ));
        assert!(matches!(
            events[2],
            StreamSegment::Progress(ref p) if p.current == Some(14) && p.total == Some(28)
        ));
        assert!(matches!(
            events[3],
            StreamSegment::Progress(ref p) if p.current == Some(28) && p.total == Some(28)
        ));
        assert!(matches!(
            events[4],
            StreamSegment::Progress(ref p) if p.label == "BiRefNet" && (p.fraction - 1.0).abs() < 1e-4
        ));
        assert_eq!(
            events[5],
            StreamSegment::Line("[OUTPUT] /tmp/character_rgba.png".to_string())
        );
    }
}
