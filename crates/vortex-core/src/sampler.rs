use std::collections::HashSet;

use serde::{Deserialize, Serialize};

/// Configuration for the Anti-Loop Sampler preventing token/phrase oscillation (`"se se se"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AntiLoopSamplerConfig {
    /// Penalty applied to tokens already present in the recent context (`> 1.0`).
    pub repetition_penalty: f32,
    /// Window of recent tokens checked for repetition penalty.
    pub repetition_window: usize,
    /// Strictly forbids generating any n-gram of this size already present in the sequence (`3` = no repeated trigrams).
    pub no_repeat_ngram_size: usize,
    /// Top-K candidate truncation before Top-P filtering.
    pub top_k: usize,
    /// Nucleus Top-P cumulative probability mass (`0.0 < top_p <= 1.0`).
    pub top_p: f32,
    /// Sampling temperature (`<= 0.0` uses deterministic argmax after penalties & ngram ban).
    pub temperature: f32,
}

impl Default for AntiLoopSamplerConfig {
    fn default() -> Self {
        Self {
            repetition_penalty: 1.30,
            repetition_window: 24,
            no_repeat_ngram_size: 3,
            top_k: 8,
            top_p: 0.90,
            temperature: 0.0,
        }
    }
}

/// Applies repetition penalty, strict n-gram repeat banning (`no_repeat_ngram_size = 3`),
/// and Top-K / Top-P filtering to select the next token ID without degenerate loops.
pub fn sample_next_token_antiloop(
    logits: &[f32],
    history: &[u16],
    cfg: &AntiLoopSamplerConfig,
    seed_step: u64,
) -> u16 {
    if logits.is_empty() {
        return 0;
    }

    let mut adjusted = logits.to_vec();

    // 1. Repetition penalty over recent window (handles both positive and negative logits properly)
    if cfg.repetition_penalty > 1.0 && cfg.repetition_window > 0 {
        let start = history.len().saturating_sub(cfg.repetition_window);
        let mut seen = HashSet::new();
        for &tok in &history[start..] {
            if seen.insert(tok) {
                if let Some(slot) = adjusted.get_mut(tok as usize) {
                    if *slot > 0.0 {
                        *slot /= cfg.repetition_penalty;
                    } else {
                        *slot *= cfg.repetition_penalty;
                    }
                }
            }
        }
    }

    // 2. Strict n-gram repeat ban (e.g. `no_repeat_ngram_size == 3` bans any repeated trigram)
    if cfg.no_repeat_ngram_size >= 2 && history.len() + 1 >= cfg.no_repeat_ngram_size {
        let n = cfg.no_repeat_ngram_size;
        let prefix = &history[history.len() - (n - 1)..];
        for win in history.windows(n) {
            if &win[..n - 1] == prefix {
                let banned = win[n - 1] as usize;
                if let Some(slot) = adjusted.get_mut(banned) {
                    *slot = f32::NEG_INFINITY;
                }
            }
        }
    }

    // 3. Top-K sorting
    let k = cfg.top_k.max(1).min(adjusted.len());
    let mut ranked: Vec<(usize, f32)> = adjusted
        .iter()
        .enumerate()
        .filter(|(_, &v)| v.is_finite())
        .map(|(i, &v)| (i, v))
        .collect();

    if ranked.is_empty() {
        // Fallback if all finite tokens were banned
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u16)
            .unwrap_or(0);
    }

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(k);

    if cfg.temperature <= 0.0 || ranked.len() == 1 {
        return ranked[0].0 as u16;
    }

    // 4. Softmax + Top-P (nucleus) sampling
    let inv_t = 1.0 / cfg.temperature.max(1e-4);
    let max_l = ranked[0].1;
    let mut probs: Vec<(usize, f32)> = ranked
        .iter()
        .map(|&(id, l)| (id, ((l - max_l) * inv_t).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
    for (_, p) in probs.iter_mut() {
        *p /= sum;
    }

    let mut cum = 0.0f32;
    let mut keep = 0usize;
    let top_p = cfg.top_p.clamp(0.05, 1.0);
    for (_, p) in &probs {
        cum += *p;
        keep += 1;
        if cum >= top_p {
            break;
        }
    }
    probs.truncate(keep.max(1));

    let norm_top_p: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
    // Deterministic PRNG draw from `seed_step ^ history_hash`
    let mut x = seed_step ^ (history.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    let u = ((x & 0xFFFF) as f32) / 65536.0 * norm_top_p;

    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if acc >= u {
            return id as u16;
        }
    }
    probs[0].0 as u16
}

/// Checks whether a token slice contains any repeated n-gram of length `n`.
pub fn has_repeated_ngram(tokens: &[u16], n: usize) -> bool {
    if n == 0 || tokens.len() < n {
        return false;
    }
    let mut seen = HashSet::new();
    for win in tokens.windows(n) {
        if !seen.insert(win) {
            return true;
        }
    }
    false
}
