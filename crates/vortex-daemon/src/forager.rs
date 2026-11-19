use std::fs;
use std::path::{Path, PathBuf};

use vortex_core::EpochSlot;

use crate::error::DaemonError;

/// Summary returned by [`crate::VortexResonanceEngine::forage_knowledge`] / `/forage <path>`.
#[derive(Clone, Debug)]
pub struct ForageReport {
    pub source_path: String,
    pub files_scanned: usize,
    pub bytes_ingested: usize,
    pub extracted_facts: usize,
    pub epitaxial_bits_added: u32,
    pub semantic_nodes_added: usize,
    pub transitions_added: usize,
    pub stages_passed: usize,
    pub new_epoch_id: u16,
    pub active_slot: EpochSlot,
}

/// Reads a single file (`.md`, `.rs`, `.txt`) or recursively reads files inside a directory,
/// bounded to `max_bytes` to respect the 8 GB RAM budget.
pub fn collect_forage_text(path: &Path, max_bytes: usize) -> Result<(String, usize), DaemonError> {
    if !path.exists() {
        return Err(DaemonError::TargetHubNotFound(format!(
            "forage path does not exist: {}",
            path.display()
        )));
    }

    let mut files = Vec::new();
    if path.is_file() {
        files.push(path.to_path_buf());
    } else if path.is_dir() {
        collect_forage_files_recursive(path, &mut files)?;
        files.sort();
    }

    let mut combined = String::new();
    let mut files_scanned = 0usize;
    for f in files {
        if combined.len() >= max_bytes {
            break;
        }
        if let Ok(raw) = fs::read_to_string(&f) {
            let remaining = max_bytes.saturating_sub(combined.len());
            let take = truncate_utf8_boundary(&raw, remaining);
            combined.push_str(take);
            combined.push('\n');
            files_scanned += 1;
        }
    }

    Ok((combined, files_scanned))
}

/// Lists `workspace_root/crates/*/src` directories for `/forage-self`.
pub fn list_workspace_crate_roots(workspace_root: &Path) -> Vec<PathBuf> {
    let crates_dir = workspace_root.join("crates");
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(&crates_dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let src = p.join("src");
        if p.is_dir() && src.is_dir() {
            out.push(src);
        }
    }
    out.sort();
    out
}

/// Finds `.rs` / `.md` files under `workspace_root/crates` whose contents mention any
/// identifier-like token from `query` (CamelCase / snake_case). Used by the curiosity loop.
pub fn find_workspace_sources_for_query(workspace_root: &Path, query: &str) -> Vec<PathBuf> {
    let needles: Vec<String> = query
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|w| {
            let chars: Vec<char> = w.chars().collect();
            if chars.len() < 4 {
                return false;
            }
            let has_upper = chars.iter().any(|c| c.is_uppercase());
            let has_lower = chars.iter().any(|c| c.is_lowercase());
            let has_snake = w.contains('_');
            (has_upper && has_lower) || has_snake
        })
        .map(|w| w.to_string())
        .collect();
    if needles.is_empty() {
        return Vec::new();
    }

    let mut files = Vec::new();
    let crates_dir = workspace_root.join("crates");
    if crates_dir.is_dir() {
        let _ = collect_forage_files_recursive(&crates_dir, &mut files);
    }
    // Also scan workspace-level markdown
    if let Ok(entries) = fs::read_dir(workspace_root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("md") {
                files.push(p);
            }
        }
    }
    files.sort();
    files.dedup();

    let mut hits = Vec::new();
    for f in files {
        let Ok(raw) = fs::read_to_string(&f) else {
            continue;
        };
        if needles.iter().any(|n| raw.contains(n)) {
            hits.push(f);
        }
    }
    hits
}

fn collect_forage_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), DaemonError> {
    let entries = fs::read_dir(dir).map_err(vortex_core::CoreError::Io)?;
    for entry in entries {
        let entry = entry.map_err(vortex_core::CoreError::Io)?;
        let p = entry.path();
        if p.is_dir() {
            if p.file_name().and_then(|n| n.to_str()) == Some("target") {
                continue;
            }
            collect_forage_files_recursive(&p, out)?;
        } else if matches!(
            p.extension().and_then(|e| e.to_str()),
            Some("rs" | "md" | "txt")
        ) {
            out.push(p);
        }
    }
    Ok(())
}

/// Step A (Structural Extraction): extracts Rust declarations (`pub struct`, `pub enum`, `pub trait`,
/// `pub fn`, `impl`), Markdown headings + first thesis, and definition sentences (`X — Y` / `X is Y`)
/// into `(trigger, concise_response)` pairs ready for `EpitaxialAppend`.
///
/// Prioritizes top-level types, headings, and functions across all files before filling remaining
/// slots with secondary definitions so multi-file directories (e.g., `crates/vortex-gate/src`)
/// never get starved by a single early file.
pub fn extract_structured_knowledge(content: &str, max_pairs: usize) -> Vec<(String, String)> {
    let mut primary_pairs: Vec<(String, String)> = Vec::new();
    let mut secondary_pairs: Vec<(String, String)> = Vec::new();
    let lines: Vec<&str> = content.lines().collect();
    let mut i = 0usize;

    while i < lines.len() {
        let trimmed = lines[i].trim();

        // 1. Markdown heading (`# Title` / `## Title`) paired with its body sentence
        if let Some(heading_raw) = trimmed.strip_prefix('#') {
            let heading = heading_raw.trim_start_matches('#').trim();
            if heading.chars().count() >= 3 {
                let mut j = i + 1;
                while j < lines.len() && lines[j].trim().is_empty() {
                    j += 1;
                }
                if j < lines.len() {
                    let body = lines[j].trim();
                    if !body.starts_with('#') && !body.starts_with("```") && body.chars().count() >= 6 {
                        push_unique_pair(&mut primary_pairs, heading, body);
                    }
                }
            }
            i += 1;
            continue;
        }

        // 2. Rust declarations (`pub struct`, `pub enum`, `pub trait`, `pub fn`, `impl`)
        if let Some((is_type_decl, trig, summary)) = extract_rust_item(&lines, i) {
            if is_type_decl {
                push_unique_pair(&mut primary_pairs, &trig, &summary);
            } else {
                push_unique_pair(&mut secondary_pairs, &trig, &summary);
            }
            i += 1;
            continue;
        }

        // 3. Definition lines (`Term — explanation` or `Term: explanation` or `Term is explanation`)
        if let Some((trig, summary)) = extract_definition_sentence(trimmed) {
            push_unique_pair(&mut secondary_pairs, &trig, &summary);
        }

        i += 1;
    }

    // Prefer distinctive CamelCase / snake_case API names so late files (trit.rs, permute.rs)
    // still survive per-crate caps during `/forage-self`.
    let rank = |trig: &str| -> usize {
        let mut score = trig.chars().count().saturating_mul(2);
        let has_upper = trig.chars().any(|c| c.is_uppercase());
        let has_lower = trig.chars().any(|c| c.is_lowercase());
        if has_upper && has_lower {
            score += 40;
        }
        if trig.contains('_') {
            score += 15;
        }
        if trig.ends_with("64")
            || trig.contains("Gate")
            || trig.contains("Crystal")
            || trig.contains("Directory")
            || trig.contains("Permuter")
            || trig.contains("Hypergraph")
        {
            score += 25;
        }
        score
    };
    primary_pairs.sort_by(|a, b| rank(&b.0).cmp(&rank(&a.0)).then_with(|| a.0.cmp(&b.0)));
    secondary_pairs.sort_by(|a, b| rank(&b.0).cmp(&rank(&a.0)).then_with(|| a.0.cmp(&b.0)));

    let mut result = Vec::with_capacity(max_pairs);
    for (t, r) in primary_pairs.into_iter().chain(secondary_pairs.into_iter()) {
        if result.len() >= max_pairs {
            break;
        }
        if !result.iter().any(|(existing, _)| existing == &t) {
            result.push((t, r));
        }
    }
    result
}

fn extract_rust_item(lines: &[&str], idx: usize) -> Option<(bool, String, String)> {
    let line = lines[idx].trim();

    // Collect nearest doc comment lines right above the declaration
    let mut doc_parts = Vec::new();
    let mut back = idx;
    while back > 0 && doc_parts.len() < 2 {
        back -= 1;
        let prev = lines[back].trim();
        if prev.starts_with("#[") {
            continue;
        }
        if let Some(doc) = prev.strip_prefix("///").or_else(|| prev.strip_prefix("//")) {
            let d = doc.trim();
            if !d.is_empty() {
                doc_parts.push(d);
            }
        } else {
            break;
        }
    }
    doc_parts.reverse();
    let doc_comment = if doc_parts.is_empty() {
        None
    } else {
        Some(doc_parts.join(" "))
    };

    for (kw, is_type) in [
        ("pub struct ", true),
        ("pub enum ", true),
        ("pub trait ", true),
        ("pub fn ", false),
    ] {
        if let Some(rest) = line.strip_prefix(kw) {
            let ident: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if ident.len() < 2 {
                return None;
            }
            // Key directly on identifier name (e.g. `DistilledContradictionHypergraph`, `TenStageGate`,
            // `route_chronos_flit`) so direct queries and partial questions both match cleanly!
            let summary = if let Some(ref doc) = doc_comment {
                format!("{line} // {doc}")
            } else {
                line.to_string()
            };
            return Some((is_type, ident, summary));
        }
    }
    None
}

fn extract_definition_sentence(line: &str) -> Option<(String, String)> {
    if line.starts_with("//") || line.starts_with("```") || line.len() < 10 {
        return None;
    }
    for sep in [" — ", " - ", ": ", " is ", " — это "] {
        if let Some((lhs, rhs)) = line.split_once(sep) {
            let lhs_t = lhs.trim().trim_matches('`').trim_matches('*');
            let rhs_t = rhs.trim();
            let lhs_words = lhs_t.split_whitespace().count();
            if (1..=6).contains(&lhs_words)
                && lhs_t.chars().count() >= 3
                && rhs_t.chars().count() >= 6
            {
                return Some((lhs_t.to_string(), line.to_string()));
            }
        }
    }
    None
}

fn push_unique_pair(pairs: &mut Vec<(String, String)>, trigger: &str, response: &str) {
    let t_clean = trigger.trim();
    if t_clean.is_empty() || pairs.iter().any(|(t, _)| t == t_clean) {
        return;
    }
    // Cap response to 108 UTF-8 bytes so it fits cleanly inside 14 ternary assoc planes (111 bytes max),
    // but always break on a whole-word / sentence boundary — never mid-token mid-word.
    let resp_clean = truncate_at_word_boundary(response.trim(), 108).to_string();
    if !resp_clean.is_empty() {
        pairs.push((t_clean.to_string(), resp_clean));
    }
}

fn truncate_utf8_boundary(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Truncates to `max_bytes` preferring the last whitespace / soft punctuation break so forage
/// facts never end mid-word (e.g. `"...gates before"` instead of `"...gates befo"`).
fn truncate_at_word_boundary(s: &str, max_bytes: usize) -> &str {
    let hard = truncate_utf8_boundary(s, max_bytes);
    if hard.len() == s.len() || hard.is_empty() {
        return hard;
    }
    let mut min_keep = (max_bytes / 3).max(16).min(hard.len());
    while min_keep > 0 && !hard.is_char_boundary(min_keep) {
        min_keep -= 1;
    }
    let search = &hard[min_keep..];
    let rel = search
        .rmatch_indices(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ';' | '.' | ':' | ')' | ']' | '}' | '—' | '-')
        })
        .map(|(i, _)| min_keep + i)
        .find(|cut| hard.is_char_boundary(*cut));
    if let Some(cut) = rel {
        let trimmed = hard[..cut].trim_end();
        if !trimmed.is_empty() {
            return trimmed;
        }
    }
    hard.trim_end()
}

#[cfg(test)]
mod tests {
    use super::truncate_at_word_boundary;

    #[test]
    fn truncate_prefers_word_boundary() {
        let s = "Enforces all 10 structural, compiler, safety, parity, and roofline gates before commit";
        let cut = truncate_at_word_boundary(s, 48);
        assert!(cut.len() <= 48);
        assert!(!cut.ends_with("befo") && !cut.ends_with("structur"));
        assert!(cut.ends_with(',') || cut.chars().last().is_some_and(|c| c.is_alphabetic()));
    }
}
