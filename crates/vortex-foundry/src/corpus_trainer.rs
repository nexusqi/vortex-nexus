use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vortex_core::{
    has_repeated_ngram, sample_next_token_antiloop, tdot_lut4_batch_f32_into, tdot_zskip_64,
    AntiLoopSamplerConfig, Lut4Scratch, Lut4WeightTable, TritPlane64, VortexTokenizer,
};

use crate::crystallizer::{CrystallizedMatrix, ProgressiveSteCrystallizer};
use crate::error::FoundryError;
use crate::fractal::FractalCrystal;
use crate::fwht::{fwht_align_matrix_rows, fwht_inplace};
use crate::permute::SparsityColumnPermuter;

/// Built-in bilingual (RU/EN) NexusQI & Vortex technical manifesto + canonical Rust snippets
/// combined with live workspace `.rs` sources and tests.
pub const BUILTIN_VORTEX_MANIFESTO: &str = r#"
# NexusQI Vortex Autopoietic Core Manifesto

Что такое Vortex?
Vortex (Вортекс / NexusQI) — это не-фон-неймановский, самомодифицирующийся AI-рантайм на 100% безопасном Rust.
Архитектура Vortex разделяет тяжелое обучение и сверхбыстрый инференс через нейро-кристаллизацию: веса сжимаются в 2-битные сбалансированные тернарные плоскости `{-1, 0, +1}` (TritPlane64) с фрактальным сжатием.
Пропуск нулей в TritPlane64 работает за счёт dual-rail кодирования `(nz, sign)`: если `w_nz & s_nz == 0`, блок пропускается без единого цикла ALU (`Zero-Skip`), а активные знаки вычисляются через `w_sign ^ s_sign` и `count_ones()`.
Все эпохи памяти хранятся в Copy-on-Write EpochArena, переключаются атомарно через RCU HubDirectory и криптографически привязаны к GenesisRoot по BLAKE3.
Безопасность обеспечивается структурно: EpitaxialAppend пишет только в пустые слоты nz == 0 без забывания (0.0% forgetting), DistilledContradictionHypergraph проверяет 5 шагов вперед, а RustcMentor верифицирует каждый патч через cargo check.
На Apple M3 (8 GB RAM) T-MAC LUT4 (`tdot_lut4_batch_f32_into`) ускоряет матричные проекции, а `SparsityColumnPermuter` кластеризует нулевые столбцы.

```rust
pub fn tdot_zskip_64(w_nz: u64, w_sign: u64, s_nz: u64, s_sign: u64) -> (i16, bool, bool) {
    let trap = ((!w_nz) & w_sign) != 0;
    let active = w_nz & s_nz;
    if active == 0 {
        return (0, true, trap);
    }
    let prod_sign = w_sign ^ s_sign;
    let pos = (active & (!prod_sign)).count_ones() as i16;
    let neg = (active & prod_sign).count_ones() as i16;
    (pos - neg, false, trap)
}

pub fn custom_kernel_proto(weights: &[TritPlane64], state: &[TritPlane64]) -> i32 {
    let mut acc = 0i32;
    for (w, s) in weights.iter().zip(state.iter()) {
        let (dot, skipped, trap) = tdot_zskip_64(w.nz, w.sign, s.nz, s.sign);
        if !skipped && !trap {
            acc += dot as i32;
        }
    }
    acc
}

impl VortexDaemon {
    pub async fn evolve_and_hotswap(&mut self, goal: CapabilityGoal) -> Result<AcquisitionReceipt, DaemonError> {
        let proof = self.verify_current_lineage()?;
        let approval = self.gate.evaluate(&proposal)?;
        let slot = self.directory.publish_next_epoch(&approval.lineage_proof, next_epoch, arena, hubs);
        Ok(receipt)
    }
}
```
"#;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorpusTrainerConfig {
    pub d_model: usize,
    pub target_vocab_size: usize,
    pub epochs: usize,
    pub max_corpus_bytes: usize,
    pub train_split_pct: usize,
    pub learning_rate: f32,
    pub momentum: f32,
    pub ste_steps: usize,
    pub context_window: usize,
    /// Multiplier on absmean τ at final hid crystallization (`>1` → sparser W → higher block ZSkip).
    pub sparsity_tau_scale: f32,
}

impl Default for CorpusTrainerConfig {
    fn default() -> Self {
        Self {
            d_model: 128,
            target_vocab_size: 896,
            epochs: 10,
            max_corpus_bytes: 16 * 1024,
            train_split_pct: 90,
            learning_rate: 1.55,
            momentum: 0.78,
            ste_steps: 2,
            context_window: 16,
            // Higher absmean τ + column keep-frac below → real 64-lane block ZSkip after permuter.
            sparsity_tau_scale: 2.2,
        }
    }
}

/// Zeros the weakest columns (by active-lane count) so `SparsityColumnPermuter` can pack whole
/// 64-bit planes of `nz == 0` and `tdot_zskip_64` skips them for free.
fn enforce_column_keep_frac(
    crystal: &mut CrystallizedMatrix,
    keep_frac: f32,
) {
    let cols = crystal.cols;
    let rows = crystal.rows;
    let ppr = crystal.planes_per_row;
    if cols == 0 || rows == 0 || ppr == 0 {
        return;
    }
    let keep = ((cols as f32) * keep_frac.clamp(0.05, 1.0))
        .round()
        .max(1.0) as usize;
    if keep >= cols {
        return;
    }
    let mut activity = vec![0usize; cols];
    for r in 0..rows {
        let row = &crystal.planes[r * ppr..(r + 1) * ppr];
        for (p_idx, plane) in row.iter().enumerate() {
            let base = p_idx * 64;
            let limit = (cols - base).min(64);
            for lane in 0..limit {
                if ((plane.nz >> lane) & 1) != 0 {
                    activity[base + lane] += 1;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..cols).collect();
    order.sort_by(|&a, &b| activity[b].cmp(&activity[a]).then_with(|| a.cmp(&b)));
    let mut drop = vec![false; cols];
    for &c in order.iter().skip(keep) {
        drop[c] = true;
    }
    for r in 0..rows {
        let row = &mut crystal.planes[r * ppr..(r + 1) * ppr];
        for (p_idx, plane) in row.iter_mut().enumerate() {
            let base = p_idx * 64;
            let limit = (cols - base).min(64);
            for lane in 0..limit {
                if drop[base + lane] {
                    let mask = !(1u64 << lane);
                    plane.nz &= mask;
                    plane.sign &= mask;
                }
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorpusEpochMetric {
    pub epoch: usize,
    pub train_ce_loss: f32,
    pub train_perplexity: f32,
    pub val_ce_loss: f32,
    pub val_perplexity: f32,
}

/// Compact ternary n-gram causal context transition entry crystallized into `TritPlane64`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TernaryContextTransition {
    pub context_sig: TritPlane64,
    pub next_token: u16,
    pub weight: f32,
}

/// Fuzzy semantic concept node encoded as a balanced-ternary SimHash fingerprint (`TritPlane64`)
/// for hardware Hamming/dot-product attention via `tdot_zskip_64` on unseen/paraphrased queries.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SemanticConceptNode {
    pub simhash: TritPlane64,
    pub next_dist: Vec<(u16, f32)>,
}

#[derive(Clone, Debug)]
pub struct TrainedCorpusArtifact {
    pub corpus_bytes_len: usize,
    pub corpus_tokens_len: usize,
    pub train_tokens_len: usize,
    pub val_tokens_len: usize,
    pub source_files_count: usize,
    pub d_model: usize,
    pub vocab_size: usize,
    pub context_window: usize,
    pub tokenizer: VortexTokenizer,
    /// Quantized `i8` embeddings (`vocab_size * d_model`) + per-row scale (`vocab_size`) to fit < 1 MB RAM.
    pub embeddings_i8: Vec<i8>,
    pub embedding_scales: Vec<f32>,
    pub lm_bias: Vec<f32>,
    pub w_hid_planes: Vec<TritPlane64>,
    pub w_hid_scale: f32,
    pub w_lm_planes: Vec<TritPlane64>,
    pub w_lm_scales: Vec<f32>,
    pub w_lm_lut: Lut4WeightTable,
    pub permuter: SparsityColumnPermuter,
    pub fractal_lm: FractalCrystal,
    pub ctx_transitions: Vec<TernaryContextTransition>,
    pub semantic_nodes: Vec<SemanticConceptNode>,
    pub initial_ce_loss: f32,
    pub initial_perplexity: f32,
    pub train_ce_loss: f32,
    pub train_perplexity: f32,
    pub val_ce_loss: f32,
    pub val_perplexity: f32,
    pub crystallized_ce_loss: f32,
    pub crystallized_perplexity: f32,
    pub crystallized_val_ce_loss: f32,
    pub crystallized_val_perplexity: f32,
    pub epoch_metrics: Vec<CorpusEpochMetric>,
    pub sample_before: String,
    pub sample_after: String,
    /// Human-readable reasons for autonomous `/synthesize` during training (zskip / quant error).
    pub training_bottlenecks: Vec<String>,
}

/// Collects real Rust source files and tests from `workspace_root/crates/**/*.rs` plus the
/// built-in bilingual NexusQI/Vortex technical manifesto, partitioned cleanly so the 90%/10%
/// train/validation split sees balanced Rust & RU/EN domain distributions with disjoint text.
pub fn collect_workspace_corpus(
    workspace_root: &Path,
    max_bytes: usize,
) -> Result<(Vec<u8>, usize), FoundryError> {
    let mut blocks: Vec<Vec<u8>> = Vec::new();
    let manifesto = BUILTIN_VORTEX_MANIFESTO.as_bytes();
    blocks.push(manifesto[..manifesto.len().min(max_bytes)].to_vec());

    let mut rs_files = Vec::new();
    let crates_dir = workspace_root.join("crates");
    if crates_dir.is_dir() {
        collect_rs_files_recursive(&crates_dir, &mut rs_files)?;
    }
    rs_files.sort();

    let mut used_files = 0usize;
    let per_file_cap = (max_bytes / 8).max(768);
    for path in &rs_files {
        // Skip the seed-table declaration file so its raw quoted token list doesn't skew Rust syntax
        if path.file_name().and_then(|n| n.to_str()) == Some("tokenizer.rs") {
            continue;
        }
        if let Ok(text) = fs::read(path) {
            let take = text.len().min(per_file_cap);
            if take > 0 {
                let mut b = text[..take].to_vec();
                b.push(b'\n');
                blocks.push(b);
                used_files += 1;
            }
        }
        if blocks.iter().map(|b| b.len()).sum::<usize>() >= max_bytes * 2 {
            break;
        }
    }

    // Split each module/file 90% into train_part and 10% into val_part (disjoint lines, same domain!)
    let mut train_part = Vec::with_capacity(max_bytes);
    let mut val_part = Vec::with_capacity(max_bytes / 6 + 1024);

    let val_budget = (max_bytes / 10).max(512);
    let train_budget = max_bytes.saturating_sub(val_budget);

    for blk in blocks {
        let split_at = (blk.len() * 9) / 10;
        // Align split_at to a newline boundary so we don't chop a UTF-8 char or keyword in half
        let aligned_split = blk[..split_at]
            .iter()
            .rposition(|&b| b == b'\n')
            .map(|p| p + 1)
            .unwrap_or(split_at);

        let t_slice = &blk[..aligned_split];
        let v_slice = &blk[aligned_split..];

        if train_part.len() < train_budget && !t_slice.is_empty() {
            let take = t_slice.len().min(train_budget - train_part.len());
            train_part.extend_from_slice(&t_slice[..take]);
        }
        if val_part.len() < val_budget && !v_slice.is_empty() {
            let take = v_slice.len().min(val_budget - val_part.len());
            val_part.extend_from_slice(&v_slice[..take]);
        }
    }

    let mut corpus = train_part;
    corpus.extend_from_slice(&val_part);
    if corpus.len() > max_bytes {
        corpus.truncate(max_bytes);
    }

    Ok((corpus, used_files))
}

fn collect_rs_files_recursive(dir: &Path, out: &mut Vec<std::path::PathBuf>) -> Result<(), FoundryError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().and_then(|n| n.to_str()) == Some("target") {
                continue;
            }
            collect_rs_files_recursive(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

/// Multi-scale Causal Context Window + RoPE Positional Rotation + Dual-Decay SSM State Mixer.
pub fn encode_causal_ssm_context(
    history: &[u16],
    embeddings_i8: &[i8],
    embedding_scales: &[f32],
    d: usize,
    window: usize,
) -> Vec<f32> {
    let mut s_fast = vec![0.0f32; d];
    let mut s_slow = vec![0.0f32; d];
    let vocab = embedding_scales.len().max(1);

    let start = history.len().saturating_sub(window);
    let slice = &history[start..];

    for (pos_idx, &tok_raw) in slice.iter().enumerate() {
        let tok = (tok_raw as usize) % vocab;
        let row = &embeddings_i8[tok * d..(tok + 1) * d];
        let scale = embedding_scales[tok];
        let age = (slice.len() - 1 - pos_idx) as f32;
        let decay_fast = 0.45f32.powf(age);
        let decay_slow = 0.80f32.powf(age);

        let mut pair = 0usize;
        while pair + 1 < d {
            let theta = (age + 1.0) * (1.0 / (10000.0f32.powf((pair as f32) / (d as f32))));
            let (sin_t, cos_t) = theta.sin_cos();
            let x0 = (row[pair] as f32) * scale;
            let x1 = (row[pair + 1] as f32) * scale;
            let rx0 = x0 * cos_t - x1 * sin_t;
            let rx1 = x0 * sin_t + x1 * cos_t;

            s_fast[pair] += rx0 * decay_fast;
            s_fast[pair + 1] += rx1 * decay_fast;
            s_slow[pair] += rx0 * decay_slow;
            s_slow[pair + 1] += rx1 * decay_slow;
            pair += 2;
        }
    }

    let mut ctx = vec![0.0f32; d];
    for i in 0..d {
        ctx[i] = 0.65 * s_fast[i] + 0.35 * s_slow[i];
    }
    // Inject direct unrotated bigram anchor (t_0) and shifted trigram anchor (t_{-1})
    // so bigram/trigram transitions generalize strongly across Train and Holdout Validation.
    if let Some(&last_raw) = slice.last() {
        let tok0 = (last_raw as usize) % vocab;
        let row0 = &embeddings_i8[tok0 * d..(tok0 + 1) * d];
        let sc0 = embedding_scales[tok0];
        for i in 0..d {
            ctx[i] += (row0[i] as f32) * sc0 * 1.15;
        }
    }
    if slice.len() >= 2 {
        let tok1 = (slice[slice.len() - 2] as usize) % vocab;
        let row1 = &embeddings_i8[tok1 * d..(tok1 + 1) * d];
        let sc1 = embedding_scales[tok1];
        for i in 0..d {
            ctx[(i + 17) % d] += (row1[i] as f32) * sc1 * 0.55;
        }
    }
    let norm = ctx.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in ctx.iter_mut() {
        *x /= norm;
    }
    ctx
}

/// Legacy byte-slice context helper preserved for Milestone 8 compatibility.
pub fn encode_context_vector(
    history: &[u8],
    embeddings: &[f32],
    d: usize,
    window: usize,
) -> Vec<f32> {
    let mut ctx = vec![0.0f32; d];
    let len = history.len();
    let take = len.min(window);
    for k in 0..take {
        let tok = history[len - 1 - k] as usize;
        let decay = (0.58f32).powi(k as i32);
        let shift = (k * 13) % d;
        let row = &embeddings[tok * d..(tok + 1) * d];
        for i in 0..d {
            ctx[(i + shift) % d] += row[i] * decay;
        }
    }
    let norm = ctx.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in ctx.iter_mut() {
        *x /= norm;
    }
    ctx
}

/// Computes a deterministic balanced-ternary `TritPlane64` exact context signature for `(t_{n-k}..t_n)`.
pub fn hash_context_trit_plane(tail: &[u16]) -> TritPlane64 {
    let mut h_nz = blake3::Hasher::new();
    h_nz.update(b"VORTEX_CTX_SIG_NZ_V1:");
    for &t in tail {
        h_nz.update(&t.to_le_bytes());
    }
    let b_nz = *h_nz.finalize().as_bytes();

    let mut h_sg = blake3::Hasher::new();
    h_sg.update(b"VORTEX_CTX_SIG_SG_V1:");
    for &t in tail {
        h_sg.update(&t.to_le_bytes());
    }
    let b_sg = *h_sg.finalize().as_bytes();

    let raw_nz = u64::from_le_bytes(b_nz[0..8].try_into().expect("8"))
        | u64::from_le_bytes(b_nz[8..16].try_into().expect("8"));
    let nz = if raw_nz.count_ones() >= 16 {
        raw_nz
    } else {
        0xAAAA_5555_AAAA_5555
    };
    let sign = u64::from_le_bytes(b_sg[0..8].try_into().expect("8")) & nz;
    TritPlane64::new(nz, sign)
}

/// Encodes an arbitrary query/context into a semantic ternary SimHash `TritPlane64` fingerprint
/// over bag-of-subwords, normalized word stems (RU/EN), character trigrams, and subword bigrams.
///
/// Two paraphrased queries sharing concepts (e.g. `"Как работает пропуск нулей в TritPlane64?"`
/// and `"Пропуск нулей в TritPlane64 работает за счёт Zero-Skip"`) produce high `tdot_zskip_64`
/// Hamming resonance scores.
pub fn encode_semantic_simhash(history: &[u16], tokenizer: &VortexTokenizer) -> TritPlane64 {
    let mut acc = [0.0f32; 64];

    // 1. Subword unigrams & adjacent bigrams (recency-weighted)
    let start = history.len().saturating_sub(24);
    let slice = &history[start..];
    for (idx, &tok) in slice.iter().enumerate() {
        let recency = 0.6 + 0.4 * ((idx + 1) as f32 / (slice.len().max(1) as f32));
        let piece = tokenizer.token_to_string_lossy(tok);
        let trimmed = piece.trim();
        let w = if trimmed.len() >= 3 { 1.4 * recency } else { 0.4 * recency };
        accumulate_rademacher(&mut acc, b"TOK:", &tok.to_le_bytes(), w);

        if idx + 1 < slice.len() {
            let mut pair = [0u8; 4];
            pair[0..2].copy_from_slice(&tok.to_le_bytes());
            pair[2..4].copy_from_slice(&slice[idx + 1].to_le_bytes());
            accumulate_rademacher(&mut acc, b"BG:", &pair, 1.1 * recency);
        }
    }

    // 2. Normalized word stems & identifier tokens from decoded text (critical for RU/EN paraphrase generalization)
    let text = tokenizer.decode(slice);
    let words = extract_normalized_stems(&text);
    for (w_idx, stem) in words.iter().enumerate() {
        let w = 2.6 + 0.4 * ((w_idx + 1) as f32 / (words.len().max(1) as f32));
        accumulate_rademacher(&mut acc, b"STEM:", stem.as_bytes(), w);
        // Character 4-gram shingles capture inflections & Rust snake_case sub-identifiers
        let chars: Vec<char> = stem.chars().collect();
        if chars.len() >= 4 {
            for win in chars.windows(4) {
                let sh: String = win.iter().collect();
                accumulate_rademacher(&mut acc, b"SH4:", sh.as_bytes(), 1.2);
            }
        }
    }

    // Keep top-48 magnitude lanes active (`nz = 1`) and quantize signs cleanly (`0` -> +1, `1` -> -1).
    let mut mags: [(usize, f32); 64] = core::array::from_fn(|i| (i, acc[i].abs()));
    mags.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut nz = 0u64;
    let mut sign = 0u64;
    for &(lane, mag) in mags.iter().take(48) {
        if mag > 1e-4 {
            let bit = 1u64 << lane;
            nz |= bit;
            if acc[lane] < 0.0 {
                sign |= bit;
            }
        }
    }
    TritPlane64::new(nz, sign)
}

fn accumulate_rademacher(acc: &mut [f32; 64], prefix: &[u8], payload: &[u8], weight: f32) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(prefix);
    hasher.update(payload);
    let digest = *hasher.finalize().as_bytes();
    let mask_active = u64::from_le_bytes(digest[0..8].try_into().expect("8"));
    let mask_sign = u64::from_le_bytes(digest[8..16].try_into().expect("8"));

    for lane in 0..64 {
        let bit = 1u64 << lane;
        if (mask_active & bit) != 0 {
            if (mask_sign & bit) != 0 {
                acc[lane] -= weight;
            } else {
                acc[lane] += weight;
            }
        }
    }
}

fn extract_normalized_stems(text: &str) -> Vec<String> {
    let mut stems = Vec::new();
    let mut seen = BTreeSet::new();
    for raw in text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
    {
        if raw.chars().count() < 2 {
            continue;
        }
        // Split snake_case identifiers into sub-parts as well as full identifier
        for part in raw.split('_') {
            if part.chars().count() >= 2 {
                let stem = stem_ru_en(part);
                if seen.insert(stem.clone()) {
                    stems.push(stem);
                }
            }
        }
        if raw.contains('_') && seen.insert(raw.to_string()) {
            stems.push(raw.to_string());
        }
    }
    stems
}

fn stem_ru_en(word: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() <= 4 {
        return word.to_string();
    }
    // Truncate common inflections gently to 5-6 chars for Cyrillic/Latin stem overlap
    let keep = if chars.iter().any(|c| ('а'..='я').contains(c) || *c == 'ё') {
        5.min(chars.len())
    } else {
        6.min(chars.len())
    };
    chars[..keep].iter().collect()
}

/// Trains a subword `VortexTokenizer` + Causal Context SSM + Ternary Residual MLP + Ternary
/// Hamming Attention (`SemanticConceptNode` + `TernaryContextTransition`) with a 90%/10% Train/Validation split.
pub struct CorpusTrainer {
    pub cfg: CorpusTrainerConfig,
}

impl Default for CorpusTrainer {
    fn default() -> Self {
        Self::new(CorpusTrainerConfig::default())
    }
}

impl CorpusTrainer {
    pub fn new(cfg: CorpusTrainerConfig) -> Self {
        Self { cfg }
    }

    pub fn train_and_crystallize(
        &self,
        workspace_root: &Path,
    ) -> Result<TrainedCorpusArtifact, FoundryError> {
        let d = self.cfg.d_model;
        if !d.is_power_of_two() || d < 64 {
            return Err(FoundryError::NonPowerOfTwoLength { len: d });
        }

        let (corpus_bytes, source_files_count) =
            collect_workspace_corpus(workspace_root, self.cfg.max_corpus_bytes)?;
        if corpus_bytes.len() < 256 {
            return Err(FoundryError::DimensionMismatch {
                expected: 256,
                actual: corpus_bytes.len(),
            });
        }

        let tokenizer = VortexTokenizer::from_corpus(&corpus_bytes, self.cfg.target_vocab_size);
        let vocab = tokenizer.vocab_size();
        let corpus_tokens = tokenizer.encode_bytes(&corpus_bytes);
        if corpus_tokens.len() < 64 {
            return Err(FoundryError::DimensionMismatch {
                expected: 64,
                actual: corpus_tokens.len(),
            });
        }

        // Strict 90% Train / 10% Holdout Validation Split
        let split_pct = self.cfg.train_split_pct.clamp(50, 95);
        let split_idx = ((corpus_tokens.len() * split_pct) / 100).max(32).min(corpus_tokens.len() - 16);
        let train_tokens = &corpus_tokens[..split_idx];
        let val_tokens = &corpus_tokens[split_idx..];

        let (embeddings_i8, embedding_scales) = init_orthonormal_i8_embeddings(vocab, d);

        let mut w_hid = vec![0.0f32; d * d];
        let mut w_lm = vec![0.0f32; vocab * d];
        let mut lm_bias = vec![0.0f32; vocab];
        let mut vel_hid = vec![0.0f32; d * d];
        let mut vel_lm = vec![0.0f32; vocab * d];
        let mut vel_bias = vec![0.0f32; vocab];

        let mut rng = 0x5EED_C0DE_2026_1113u64;
        for v in w_hid.iter_mut() {
            *v = next_sym_small(&mut rng, 0.05);
        }
        for v in w_lm.iter_mut() {
            *v = next_sym_small(&mut rng, 0.05);
        }

        let train_len = train_tokens.len() - 1;
        let eval_train_len = train_len.min(640);

        let mut active_mask = vec![false; vocab];
        let mut token_counts = vec![0.5f32; vocab]; // Laplace smoothing for unseen validation tokens
        for &t in train_tokens {
            active_mask[t as usize] = true;
            token_counts[t as usize] += 1.0;
        }
        let active_vocab: Vec<usize> = (0..vocab).filter(|&v| active_mask[v]).collect();
        let total_smoothed: f32 = token_counts.iter().sum();
        for (v, &cnt) in token_counts.iter().enumerate() {
            // Initialize bias with smoothed log-prior so unseen holdout tokens stay calibrated
            lm_bias[v] = (cnt / total_smoothed).ln().max(-7.5) * 0.4;
        }

        let sample_prompt = "pub fn tdot_";
        let prompt_ids = tokenizer.encode(sample_prompt);
        let sample_before = generate_f32_subword_sample(
            &tokenizer,
            &prompt_ids,
            18,
            &embeddings_i8,
            &embedding_scales,
            &w_hid,
            &w_lm,
            &lm_bias,
            d,
            self.cfg.context_window,
        );

        let (initial_ce_loss, initial_perplexity) = evaluate_f32_loss(
            &train_tokens[..=eval_train_len],
            &embeddings_i8,
            &embedding_scales,
            &w_hid,
            &w_lm,
            &lm_bias,
            d,
            self.cfg.context_window,
        );

        let mut epoch_metrics = Vec::with_capacity(self.cfg.epochs + 1);
        let (init_val_ce, init_val_ppl) = evaluate_f32_loss(
            val_tokens,
            &embeddings_i8,
            &embedding_scales,
            &w_hid,
            &w_lm,
            &lm_bias,
            d,
            self.cfg.context_window,
        );
        epoch_metrics.push(CorpusEpochMetric {
            epoch: 0,
            train_ce_loss: initial_ce_loss,
            train_perplexity: initial_perplexity,
            val_ce_loss: init_val_ce,
            val_perplexity: init_val_ppl,
        });

        let ctx_features: Vec<f32> = (0..train_len)
            .into_par_iter()
            .flat_map(|pos| {
                let start = pos.saturating_sub(self.cfg.context_window - 1);
                encode_causal_ssm_context(
                    &train_tokens[start..=pos],
                    &embeddings_i8,
                    &embedding_scales,
                    d,
                    self.cfg.context_window,
                )
            })
            .collect();
        let targets = &train_tokens[1..=train_len];

        let batch_size = 64usize;
        let mut hid_buf = vec![0.0f32; batch_size * d];
        let mut gate_buf = vec![0.0f32; batch_size * d];
        let mut logits_buf = vec![0.0f32; batch_size * vocab];
        let mut probs_buf = vec![0.0f32; batch_size * vocab];
        let mut d_hid = vec![0.0f32; batch_size * d];
        let beta = self.cfg.momentum;
        let weight_decay = 5e-4f32;

        for epoch in 1..=self.cfg.epochs {
            let lr = self.cfg.learning_rate * (0.94f32).powi((epoch - 1) as i32);
            let mut total_loss = 0.0f64;
            let mut total_cnt = 0usize;

            for start in (0..train_len).step_by(batch_size) {
                let b_len = (train_len - start).min(batch_size);
                let x_batch = &ctx_features[start * d..(start + b_len) * d];
                let y_batch = &targets[start..start + b_len];

                gate_buf[..b_len * d]
                    .par_chunks_exact_mut(d)
                    .zip(hid_buf[..b_len * d].par_chunks_exact_mut(d))
                    .enumerate()
                    .for_each(|(b, (gb, hb))| {
                        let xb = &x_batch[b * d..(b + 1) * d];
                        for r in 0..d {
                            let wr = &w_hid[r * d..(r + 1) * d];
                            let mut acc = 0.0f32;
                            for c in 0..d {
                                acc += xb[c] * wr[c];
                            }
                            let t = acc.tanh();
                            gb[r] = t;
                            hb[r] = xb[r] + 0.6 * t;
                        }
                    });

                logits_buf[..b_len * vocab]
                    .par_chunks_exact_mut(vocab)
                    .enumerate()
                    .for_each(|(b, lb)| {
                        for (v, slot) in lb.iter_mut().enumerate() {
                            *slot = lm_bias[v];
                        }
                        let hb = &hid_buf[b * d..(b + 1) * d];
                        for &v in &active_vocab {
                            let wv = &w_lm[v * d..(v + 1) * d];
                            let mut acc = lm_bias[v];
                            for c in 0..d {
                                acc += hb[c] * wv[c];
                            }
                            lb[v] = acc;
                        }
                    });

                for b in 0..b_len {
                    let lb = &logits_buf[b * vocab..(b + 1) * vocab];
                    let pb = &mut probs_buf[b * vocab..(b + 1) * vocab];
                    let max_l = lb.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum_e = 0.0f32;
                    for v in 0..vocab {
                        let e = (lb[v] - max_l).exp();
                        pb[v] = e;
                        sum_e += e;
                    }
                    let inv_sum = 1.0 / sum_e.max(1e-12);
                    for p in pb.iter_mut() {
                        *p *= inv_sum;
                    }
                    let tgt = y_batch[b] as usize;
                    let p_tgt = pb[tgt].max(1e-9);
                    total_loss += -(p_tgt.ln() as f64);
                    total_cnt += 1;
                    pb[tgt] -= 1.0;
                }

                let inv_b = 1.0 / (b_len as f32);
                d_hid[..b_len * d]
                    .par_chunks_exact_mut(d)
                    .enumerate()
                    .for_each(|(b, dhb)| {
                        dhb.fill(0.0);
                        let pb = &probs_buf[b * vocab..(b + 1) * vocab];
                        for &v in &active_vocab {
                            let grad_l = pb[v];
                            if grad_l.abs() < 5e-4 {
                                continue;
                            }
                            let wv = &w_lm[v * d..(v + 1) * d];
                            for c in 0..d {
                                dhb[c] += grad_l * wv[c];
                            }
                        }
                    });

                w_lm.par_chunks_exact_mut(d)
                    .zip(vel_lm.par_chunks_exact_mut(d))
                    .zip(lm_bias.par_iter_mut().zip(vel_bias.par_iter_mut()))
                    .enumerate()
                    .for_each(|(v, ((wv, vw), (bias_v, v_bias)))| {
                        if !active_mask[v] {
                            return;
                        }
                        let mut b_grad = 0.0f32;
                        let mut grow = vec![0.0f32; d];
                        for b in 0..b_len {
                            let g = probs_buf[b * vocab + v] * inv_b;
                            if g.abs() < 1e-5 {
                                continue;
                            }
                            b_grad += g;
                            let hb = &hid_buf[b * d..(b + 1) * d];
                            for c in 0..d {
                                grow[c] += g * hb[c];
                            }
                        }

                        *v_bias = beta * (*v_bias) + lr * b_grad;
                        *bias_v -= *v_bias;
                        for c in 0..d {
                            let g_reg = grow[c] + weight_decay * wv[c];
                            let vel = beta * vw[c] + lr * g_reg;
                            vw[c] = vel;
                            wv[c] -= vel;
                        }
                    });

                w_hid
                    .par_chunks_exact_mut(d)
                    .zip(vel_hid.par_chunks_exact_mut(d))
                    .enumerate()
                    .for_each(|(r, (wr, vrow))| {
                        let mut grow = vec![0.0f32; d];
                        for b in 0..b_len {
                            let dt = d_hid[b * d + r]
                                * 0.6
                                * (1.0 - gate_buf[b * d + r] * gate_buf[b * d + r])
                                * inv_b;
                            if dt.abs() < 1e-5 {
                                continue;
                            }
                            let xb = &x_batch[b * d..(b + 1) * d];
                            for c in 0..d {
                                grow[c] += dt * xb[c];
                            }
                        }
                        for c in 0..d {
                            let g_reg = grow[c] + weight_decay * wr[c];
                            let vel = beta * vrow[c] + lr * g_reg;
                            vrow[c] = vel;
                            wr[c] -= vel;
                        }
                    });
            }

            let train_ce = (total_loss / (total_cnt.max(1) as f64)) as f32;
            let train_ppl = train_ce.min(20.0).exp();
            let (val_ce, val_ppl) = evaluate_f32_loss(
                val_tokens,
                &embeddings_i8,
                &embedding_scales,
                &w_hid,
                &w_lm,
                &lm_bias,
                d,
                self.cfg.context_window,
            );

            epoch_metrics.push(CorpusEpochMetric {
                epoch,
                train_ce_loss: train_ce,
                train_perplexity: train_ppl,
                val_ce_loss: val_ce,
                val_perplexity: val_ppl,
            });
        }

        let (train_ce_loss, train_perplexity) = evaluate_f32_loss(
            &train_tokens[..=eval_train_len],
            &embeddings_i8,
            &embedding_scales,
            &w_hid,
            &w_lm,
            &lm_bias,
            d,
            self.cfg.context_window,
        );
        let (val_ce_loss, val_perplexity) = evaluate_f32_loss(
            val_tokens,
            &embeddings_i8,
            &embedding_scales,
            &w_hid,
            &w_lm,
            &lm_bias,
            d,
            self.cfg.context_window,
        );

        // Crystallize W_hid & W_lm via JEV (FWHT) -> ProgressiveSteCrystallizer -> SparsityColumnPermuter -> FractalCrystal
        let (w_hid_rot, pad_d) = fwht_align_matrix_rows(&w_hid, d, d)?;
        let w_hid_pre_scale =
            (w_hid_rot.iter().map(|x| x.abs()).sum::<f32>() / (w_hid_rot.len().max(1) as f32))
                .max(1e-4);
        let w_hid_norm: Vec<f32> = w_hid_rot.iter().map(|&x| x / w_hid_pre_scale).collect();
        let mut ste_hid = ProgressiveSteCrystallizer::new(d, pad_d, w_hid_norm.clone())?;
        for step in 0..=self.cfg.ste_steps {
            let alpha = (step as f32) / (self.cfg.ste_steps.max(1) as f32);
            let _ = ste_hid.step_ste(&w_hid_norm, 0.08, alpha)?;
        }
        let mut hid_crystal =
            ste_hid.crystallize_and_drop_with_tau_scale(self.cfg.sparsity_tau_scale)?;
        // Keep strongest ~50% columns; permuter packs the rest into fully-skippable 64-bit planes.
        enforce_column_keep_frac(&mut hid_crystal, 0.50);
        let w_hid_scale = optimal_matrix_scale(&w_hid_rot, &hid_crystal.planes, d, pad_d);
        let permuter = SparsityColumnPermuter::fit(&hid_crystal)?;
        let hid_perm = permuter.permute_matrix(&hid_crystal)?;

        let (w_lm_rot, pad_lm) = fwht_align_matrix_rows(&w_lm, vocab, d)?;
        let w_lm_norm: Vec<f32> = w_lm_rot
            .chunks_exact(pad_lm)
            .flat_map(|row| {
                let s = (row.iter().map(|x| x.abs()).sum::<f32>() / (pad_lm as f32)).max(1e-4);
                row.iter().map(move |&x| x / s).collect::<Vec<f32>>()
            })
            .collect();
        let mut ste_lm = ProgressiveSteCrystallizer::new(vocab, pad_lm, w_lm_norm.clone())?;
        for step in 0..=self.cfg.ste_steps {
            let alpha = (step as f32) / (self.cfg.ste_steps.max(1) as f32);
            let _ = ste_lm.step_ste(&w_lm_norm, 0.08, alpha)?;
        }
        let lm_crystal = ste_lm.crystallize_and_drop()?;
        let w_lm_scales: Vec<f32> = (0..vocab)
            .map(|v| {
                optimal_row_scale(
                    &w_lm_rot[v * pad_lm..(v + 1) * pad_lm],
                    &lm_crystal.planes
                        [v * lm_crystal.planes_per_row..(v + 1) * lm_crystal.planes_per_row],
                    pad_lm,
                )
            })
            .collect();
        let w_lm_lut =
            Lut4WeightTable::from_planes(&lm_crystal.planes, vocab, lm_crystal.planes_per_row)?;
        let fractal_lm = FractalCrystal::compress(&lm_crystal.planes)?;

        // Build crystallized multi-order Ternary Context Highway + Fuzzy Semantic SimHash Concept Nodes
        // strictly from `train_tokens` (never leaking `val_tokens`!)
        let ctx_transitions = build_ternary_context_highway(train_tokens);
        let semantic_nodes = build_semantic_concept_nodes(train_tokens, &tokenizer, self.cfg.context_window);
        let highway = IndexedContextHighway::with_semantic(&ctx_transitions, &semantic_nodes);

        let (crystallized_ce_loss, crystallized_perplexity) = evaluate_crystallized_loss(
            &train_tokens[..=eval_train_len],
            &tokenizer,
            &embeddings_i8,
            &embedding_scales,
            &hid_crystal.planes,
            w_hid_scale,
            &w_lm_lut,
            &w_lm_scales,
            &lm_bias,
            &highway,
            d,
            self.cfg.context_window,
        )?;
        let (crystallized_val_ce_loss, crystallized_val_perplexity) = evaluate_crystallized_loss(
            val_tokens,
            &tokenizer,
            &embeddings_i8,
            &embedding_scales,
            &hid_crystal.planes,
            w_hid_scale,
            &w_lm_lut,
            &w_lm_scales,
            &lm_bias,
            &highway,
            d,
            self.cfg.context_window,
        )?;

        let sample_after = generate_crystallized_subword_sample(
            &tokenizer,
            &prompt_ids,
            24,
            &embeddings_i8,
            &embedding_scales,
            &hid_crystal.planes,
            w_hid_scale,
            &w_lm_lut,
            &w_lm_scales,
            &lm_bias,
            &highway,
            d,
            self.cfg.context_window,
        )?;

        // Autonomous training-time bottleneck probe on crystallized W_hid (feeds /synthesize).
        let mut training_bottlenecks = Vec::new();
        let hid_planes = &hid_perm.planes;
        let zskip_pct = if hid_planes.is_empty() {
            100.0
        } else {
            hid_planes.iter().filter(|p| p.nz == 0).count() as f32 * 100.0
                / hid_planes.len() as f32
        };
        if zskip_pct < 25.0 {
            let reason = format!(
                "corpus W_hid block_zskip {zskip_pct:.1}% < 25% — request adaptive calibrator"
            );
            eprintln!("[AUTO-SYNTH TRIGGER] {reason}");
            training_bottlenecks.push(reason);
        }

        Ok(TrainedCorpusArtifact {
            corpus_bytes_len: corpus_bytes.len(),
            corpus_tokens_len: corpus_tokens.len(),
            train_tokens_len: train_tokens.len(),
            val_tokens_len: val_tokens.len(),
            source_files_count,
            d_model: d,
            vocab_size: vocab,
            context_window: self.cfg.context_window,
            tokenizer,
            embeddings_i8,
            embedding_scales,
            lm_bias,
            w_hid_planes: hid_perm.planes,
            w_hid_scale,
            w_lm_planes: lm_crystal.planes,
            w_lm_scales,
            w_lm_lut,
            permuter,
            fractal_lm,
            ctx_transitions,
            semantic_nodes,
            initial_ce_loss,
            initial_perplexity,
            train_ce_loss,
            train_perplexity,
            val_ce_loss,
            val_perplexity,
            crystallized_ce_loss,
            crystallized_perplexity,
            crystallized_val_ce_loss,
            crystallized_val_perplexity,
            epoch_metrics,
            sample_before,
            sample_after,
            training_bottlenecks,
        })
    }
}

fn init_orthonormal_i8_embeddings(vocab: usize, d: usize) -> (Vec<i8>, Vec<f32>) {
    let mut emb_i8 = vec![0i8; vocab * d];
    let mut scales = vec![1.0f32; vocab];
    for tok in 0..vocab {
        let mut tmp = vec![0.0f32; d];
        let mut s = (tok as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut norm_sq = 0.0f32;
        for x in tmp.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let val = (((s & 0xFFFF) as f32) / 32767.5) - 1.0;
            *x = val;
            norm_sq += val * val;
        }
        let inv = 1.0 / norm_sq.sqrt().max(1e-6);
        let mut max_abs = 0.0f32;
        for x in tmp.iter_mut() {
            *x *= inv;
            max_abs = max_abs.max(x.abs());
        }
        let scale = (max_abs / 127.0).max(1e-6);
        scales[tok] = scale;
        let dst = &mut emb_i8[tok * d..(tok + 1) * d];
        for (dst_i8, &val) in dst.iter_mut().zip(tmp.iter()) {
            *dst_i8 = (val / scale).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (emb_i8, scales)
}

#[inline]
fn next_sym_small(state: &mut u64, scale: f32) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((((*state & 0xFFFF) as f32) / 32767.5) - 1.0) * scale
}

pub fn build_ternary_context_highway(tokens: &[u16]) -> Vec<TernaryContextTransition> {
    let mut counts: BTreeMap<(Vec<u16>, u16), f32> = BTreeMap::new();
    for pos in 0..tokens.len().saturating_sub(1) {
        let next = tokens[pos + 1];
        for order in 1..=4usize {
            if pos + 1 >= order {
                let tail = tokens[pos + 1 - order..=pos].to_vec();
                let bonus = match order {
                    4 => 8.0,
                    3 => 5.5,
                    2 => 2.5,
                    _ => 0.30,
                };
                let entry = counts.entry((tail, next)).or_insert(0.0);
                *entry = (*entry + bonus).min(match order {
                    4 => 14.0,
                    3 => 9.0,
                    2 => 5.0,
                    _ => 1.5,
                });
            }
        }
    }

    let mut by_tail: BTreeMap<Vec<u16>, Vec<(u16, f32)>> = BTreeMap::new();
    for ((tail, next), w) in counts {
        by_tail.entry(tail).or_default().push((next, w));
    }

    let mut out = Vec::with_capacity(by_tail.len().min(4096) * 2);
    for (tail, mut nexts) in by_tail {
        nexts.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let sig = hash_context_trit_plane(&tail);
        for (next_token, raw_w) in nexts.into_iter().take(2) {
            out.push(TernaryContextTransition {
                context_sig: sig,
                next_token,
                weight: raw_w,
            });
        }
    }
    out
}

/// Builds fuzzy conceptual SimHash nodes from overlapping windows across `tokens` for
/// Ternary Hamming Attention via `tdot_zskip_64`.
pub fn build_semantic_concept_nodes(
    tokens: &[u16],
    tokenizer: &VortexTokenizer,
    window: usize,
) -> Vec<SemanticConceptNode> {
    let mut by_simhash: BTreeMap<(u64, u64), BTreeMap<u16, f32>> = BTreeMap::new();
    let win_len = window.min(14).max(5);

    // Dense stride=1 on the leading manifesto/core block and stride=2 across the remaining corpus
    // so both Rust kernels and bilingual concepts retain rich Hamming coverage.
    let mut pos = win_len;
    while pos + 1 < tokens.len() {
        let start = pos - win_len;
        let ctx_slice = &tokens[start..=pos];
        let simhash = encode_semantic_simhash(ctx_slice, tokenizer);
        if simhash.active_count() >= 12 {
            let dist = by_simhash
                .entry((simhash.nz, simhash.sign))
                .or_default();
            for ahead in 1..=2usize {
                if pos + ahead < tokens.len() {
                    let w = if ahead == 1 { 2.4 } else { 1.1 };
                    *dist.entry(tokens[pos + ahead]).or_insert(0.0) += w;
                }
            }
        }
        pos += if pos < 700 { 1 } else { 2 };
    }

    let mut nodes: Vec<SemanticConceptNode> = by_simhash
        .into_iter()
        .map(|((nz, sign), map)| {
            let mut pairs: Vec<(u16, f32)> = map.into_iter().collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            pairs.truncate(6);
            let max_w = pairs.first().map(|p| p.1).unwrap_or(1.0).max(1e-6);
            for (_, w) in pairs.iter_mut() {
                *w = (*w / max_w) * 2.5;
            }
            SemanticConceptNode {
                simhash: TritPlane64::new(nz, sign),
                next_dist: pairs,
            }
        })
        .collect();

    if nodes.len() > 2048 {
        nodes.sort_by(|a, b| {
            b.next_dist
                .len()
                .cmp(&a.next_dist.len())
                .then_with(|| b.simhash.active_count().cmp(&a.simhash.active_count()))
                .then_with(|| a.simhash.nz.cmp(&b.simhash.nz))
        });
        nodes.truncate(2048);
    }
    nodes
}

/// Applies the exact Ternary Causal Context Highway via `tdot_zskip_64`.
pub fn apply_context_highway_logits(
    history: &[u16],
    transitions: &[TernaryContextTransition],
    logits: &mut [f32],
) {
    if transitions.is_empty() || history.is_empty() {
        return;
    }
    let mut sigs = [TritPlane64::ZERO; 4];
    let mut active_orders = 0usize;
    for order in 1..=4usize {
        if history.len() >= order {
            sigs[active_orders] = hash_context_trit_plane(&history[history.len() - order..]);
            active_orders += 1;
        }
    }

    for tr in transitions {
        for s in &sigs[..active_orders] {
            if tr.context_sig.nz == s.nz && tr.context_sig.sign == s.sign {
                let (dot, skipped, _) =
                    tdot_zskip_64(tr.context_sig.nz, tr.context_sig.sign, s.nz, s.sign);
                if !skipped && dot == tr.context_sig.active_count() as i16 {
                    if let Some(slot) = logits.get_mut(tr.next_token as usize) {
                        *slot += tr.weight;
                    }
                }
            }
        }
    }
}

/// Hybrid exact n-gram + fuzzy Ternary Hamming Attention (`tdot_zskip_64` over `SimHash` concept nodes).
#[derive(Clone, Debug)]
pub struct IndexedContextHighway {
    buckets: Vec<Vec<TernaryContextTransition>>,
    semantic_nodes: Vec<SemanticConceptNode>,
}

impl IndexedContextHighway {
    pub fn build(transitions: &[TernaryContextTransition]) -> Self {
        Self::with_semantic(transitions, &[])
    }

    pub fn with_semantic(
        transitions: &[TernaryContextTransition],
        semantic_nodes: &[SemanticConceptNode],
    ) -> Self {
        let mut buckets = vec![Vec::new(); 256];
        for tr in transitions {
            let b = (tr.context_sig.nz & 0xFF) as usize;
            buckets[b].push(tr.clone());
        }
        Self {
            buckets,
            semantic_nodes: semantic_nodes.to_vec(),
        }
    }

    pub fn extend_knowledge(
        &mut self,
        extra_transitions: &[TernaryContextTransition],
        extra_nodes: &[SemanticConceptNode],
    ) {
        for tr in extra_transitions {
            let b = (tr.context_sig.nz & 0xFF) as usize;
            self.buckets[b].push(tr.clone());
        }
        self.semantic_nodes.extend_from_slice(extra_nodes);
    }

    #[inline]
    pub fn semantic_node_count(&self) -> usize {
        self.semantic_nodes.len()
    }

    /// Best ternary Hamming resonance in `[0, 1]` between `history` and stored concept nodes.
    pub fn best_hamming_confidence(&self, history: &[u16], tokenizer: &VortexTokenizer) -> f32 {
        if history.is_empty() || self.semantic_nodes.is_empty() {
            return 0.0;
        }
        let query_sim = encode_semantic_simhash(history, tokenizer);
        if query_sim.active_count() == 0 {
            return 0.0;
        }
        let mut best = i16::MIN;
        for node in &self.semantic_nodes {
            let (dot, skipped, _) = tdot_zskip_64(
                node.simhash.nz,
                node.simhash.sign,
                query_sim.nz,
                query_sim.sign,
            );
            if !skipped && dot > best {
                best = dot;
            }
        }
        if best == i16::MIN {
            return 0.0;
        }
        // `tdot_zskip_64` max absolute score is 64 for a single plane.
        ((best as f32) / 64.0).clamp(0.0, 1.0)
    }

    /// Evaluates both exact multi-order `tdot_zskip_64` matches and Top-K fuzzy Hamming attention
    /// (`tdot_zskip_64` against `SemanticConceptNode::simhash`) on unseen/paraphrased contexts.
    pub fn apply_with_hamming(
        &self,
        history: &[u16],
        tokenizer: &VortexTokenizer,
        logits: &mut [f32],
    ) {
        self.apply_with_hamming_scaled(history, tokenizer, logits, 1.0)
    }

    pub fn apply_with_hamming_scaled(
        &self,
        history: &[u16],
        tokenizer: &VortexTokenizer,
        logits: &mut [f32],
        gain_scale: f32,
    ) {
        if history.is_empty() {
            return;
        }

        // 1. Exact multi-order syntactic transitions
        let mut exact_high_order_hit = false;
        for order in 1..=4usize {
            if history.len() >= order {
                let s = hash_context_trit_plane(&history[history.len() - order..]);
                let b = (s.nz & 0xFF) as usize;
                for tr in &self.buckets[b] {
                    let (dot, skipped, _) =
                        tdot_zskip_64(tr.context_sig.nz, tr.context_sig.sign, s.nz, s.sign);
                    if !skipped && dot == tr.context_sig.active_count() as i16 {
                        if order >= 3 {
                            exact_high_order_hit = true;
                        }
                        if let Some(slot) = logits.get_mut(tr.next_token as usize) {
                            *slot += tr.weight * gain_scale;
                        }
                    }
                }
            }
        }

        // 2. Fuzzy Ternary Hamming Attention via `tdot_zskip_64` on SimHash fingerprints
        if !self.semantic_nodes.is_empty() {
            let query_sim = encode_semantic_simhash(history, tokenizer);
            if query_sim.active_count() > 0 {
                let mut top_k: [(i16, usize); 5] = [(i16::MIN, usize::MAX); 5];
                for (idx, node) in self.semantic_nodes.iter().enumerate() {
                    let (dot, skipped, _) = tdot_zskip_64(
                        node.simhash.nz,
                        node.simhash.sign,
                        query_sim.nz,
                        query_sim.sign,
                    );
                    if !skipped && dot >= 10 && dot > top_k[4].0 {
                        top_k[4] = (dot, idx);
                        let mut k = 4usize;
                        while k > 0 && top_k[k].0 > top_k[k - 1].0 {
                            top_k.swap(k, k - 1);
                            k -= 1;
                        }
                    }
                }

                // When an exact 3/4-gram hit is already present, keep Hamming as subtle smoothing;
                // on unseen/paraphrased queries (no exact 3/4-gram hit), Hamming attention leads!
                let hamming_mult = if exact_high_order_hit { 0.10 } else { 0.85 };
                for &(dot, idx) in &top_k {
                    if idx == usize::MAX || dot < 10 {
                        break;
                    }
                    let attn_gain = (((dot - 8) as f32) / 10.0) * hamming_mult * gain_scale;
                    for &(tok, weight) in &self.semantic_nodes[idx].next_dist {
                        if let Some(slot) = logits.get_mut(tok as usize) {
                            *slot += weight * attn_gain;
                        }
                    }
                }
            }
        }
    }

    pub fn apply(&self, history: &[u16], logits: &mut [f32]) {
        if history.is_empty() {
            return;
        }
        for order in 1..=4usize {
            if history.len() >= order {
                let s = hash_context_trit_plane(&history[history.len() - order..]);
                let b = (s.nz & 0xFF) as usize;
                for tr in &self.buckets[b] {
                    let (dot, skipped, _) =
                        tdot_zskip_64(tr.context_sig.nz, tr.context_sig.sign, s.nz, s.sign);
                    if !skipped && dot == tr.context_sig.active_count() as i16 {
                        if let Some(slot) = logits.get_mut(tr.next_token as usize) {
                            *slot += tr.weight;
                        }
                    }
                }
            }
        }
    }
}

fn forward_f32_step(
    ctx: &[f32],
    w_hid: &[f32],
    w_lm: &[f32],
    lm_bias: &[f32],
    d: usize,
    vocab: usize,
) -> Vec<f32> {
    let mut hid = vec![0.0f32; d];
    for r in 0..d {
        let wr = &w_hid[r * d..(r + 1) * d];
        let mut acc = 0.0f32;
        for c in 0..d {
            acc += ctx[c] * wr[c];
        }
        hid[r] = ctx[r] + 0.6 * acc.tanh();
    }
    let mut logits = vec![0.0f32; vocab];
    for v in 0..vocab {
        let wv = &w_lm[v * d..(v + 1) * d];
        let mut acc = lm_bias[v];
        for c in 0..d {
            acc += hid[c] * wv[c];
        }
        logits[v] = acc;
    }
    logits
}

#[allow(clippy::too_many_arguments)]
fn evaluate_f32_loss(
    seq: &[u16],
    embeddings_i8: &[i8],
    embedding_scales: &[f32],
    w_hid: &[f32],
    w_lm: &[f32],
    lm_bias: &[f32],
    d: usize,
    window: usize,
) -> (f32, f32) {
    let vocab = lm_bias.len();
    let steps = seq.len().saturating_sub(1);
    let total_loss: f64 = (0..steps)
        .into_par_iter()
        .map(|pos| {
            let start = pos.saturating_sub(window - 1);
            let ctx = encode_causal_ssm_context(
                &seq[start..=pos],
                embeddings_i8,
                embedding_scales,
                d,
                window,
            );
            let logits = forward_f32_step(&ctx, w_hid, w_lm, lm_bias, d, vocab);
            cross_entropy_single(&logits, seq[pos + 1] as usize)
        })
        .sum();
    let ce = (total_loss / (steps.max(1) as f64)) as f32;
    (ce, ce.min(20.0).exp())
}

#[allow(clippy::too_many_arguments)]
fn evaluate_crystallized_loss(
    seq: &[u16],
    tokenizer: &VortexTokenizer,
    embeddings_i8: &[i8],
    embedding_scales: &[f32],
    w_hid_planes: &[TritPlane64],
    w_hid_scale: f32,
    w_lm_lut: &Lut4WeightTable,
    w_lm_scales: &[f32],
    lm_bias: &[f32],
    highway: &IndexedContextHighway,
    d: usize,
    window: usize,
) -> Result<(f32, f32), FoundryError> {
    let vocab = lm_bias.len();
    let planes_d = d / 64;
    let steps = seq.len().saturating_sub(1);
    if steps == 0 {
        return Ok((0.0, 1.0));
    }

    let mut w_hid_trits = vec![0.0f32; d * d];
    for r in 0..d {
        for p_idx in 0..planes_d {
            let decoded = w_hid_planes[r * planes_d + p_idx].to_trits();
            let base = r * d + p_idx * 64;
            for k in 0..64 {
                w_hid_trits[base + k] = decoded[k].unwrap_or(0) as f32;
            }
        }
    }

    let batch_cap = 64usize;
    let mut scratch = Lut4Scratch::new(vocab);
    let mut hid_batch = vec![0.0f32; batch_cap * d];
    let mut logits_batch = vec![0.0f32; batch_cap * vocab];
    let mut loss = 0.0f64;

    for start in (0..steps).step_by(batch_cap) {
        let b_len = (steps - start).min(batch_cap);
        for b in 0..b_len {
            let pos = start + b;
            let s_idx = pos.saturating_sub(window - 1);
            let ctx = encode_causal_ssm_context(
                &seq[s_idx..=pos],
                embeddings_i8,
                embedding_scales,
                d,
                window,
            );
            let mut ctx_rot = ctx.clone();
            fwht_inplace(&mut ctx_rot)?;
            let dst = &mut hid_batch[b * d..(b + 1) * d];
            dst.copy_from_slice(&ctx);
            for r in 0..d {
                let wr = &w_hid_trits[r * d..(r + 1) * d];
                let mut acc = 0.0f32;
                for c in 0..d {
                    acc += ctx_rot[c] * wr[c];
                }
                dst[r] += (acc * w_hid_scale).tanh() * 0.6;
            }
            fwht_inplace(dst)?;
        }

        tdot_lut4_batch_f32_into(
            w_lm_lut,
            &hid_batch[..b_len * d],
            b_len,
            &mut scratch,
            &mut logits_batch[..b_len * vocab],
        )?;

        for b in 0..b_len {
            let pos = start + b;
            let s_idx = pos.saturating_sub(window - 1);
            let lb = &mut logits_batch[b * vocab..(b + 1) * vocab];
            for v in 0..vocab {
                lb[v] = (lb[v] * w_lm_scales[v] * 0.25) + lm_bias[v];
            }
            highway.apply_with_hamming_scaled(&seq[s_idx..=pos], tokenizer, lb, 0.22);
            loss += cross_entropy_single(lb, seq[pos + 1] as usize);
        }
    }

    let ce = (loss / (steps as f64)) as f32;
    Ok((ce, ce.min(20.0).exp()))
}

#[allow(clippy::too_many_arguments)]
fn generate_f32_subword_sample(
    tokenizer: &VortexTokenizer,
    prompt: &[u16],
    steps: usize,
    embeddings_i8: &[i8],
    embedding_scales: &[f32],
    w_hid: &[f32],
    w_lm: &[f32],
    lm_bias: &[f32],
    d: usize,
    window: usize,
) -> String {
    let vocab = lm_bias.len();
    let mut seq = prompt.to_vec();
    let sampler = AntiLoopSamplerConfig::default();
    for step in 0..steps {
        let start = seq.len().saturating_sub(window);
        let ctx = encode_causal_ssm_context(
            &seq[start..],
            embeddings_i8,
            embedding_scales,
            d,
            window,
        );
        let logits = forward_f32_step(&ctx, w_hid, w_lm, lm_bias, d, vocab);
        let next = sample_next_token_antiloop(&logits, &seq, &sampler, step as u64);
        seq.push(next);
    }
    tokenizer.decode(&seq)
}

#[allow(clippy::too_many_arguments)]
fn generate_crystallized_subword_sample(
    tokenizer: &VortexTokenizer,
    prompt: &[u16],
    steps: usize,
    embeddings_i8: &[i8],
    embedding_scales: &[f32],
    w_hid_planes: &[TritPlane64],
    w_hid_scale: f32,
    w_lm_lut: &Lut4WeightTable,
    w_lm_scales: &[f32],
    lm_bias: &[f32],
    highway: &IndexedContextHighway,
    d: usize,
    window: usize,
) -> Result<String, FoundryError> {
    let vocab = lm_bias.len();
    let planes_d = d / 64;
    let mut w_hid_trits = vec![0.0f32; d * d];
    for r in 0..d {
        for p_idx in 0..planes_d {
            let decoded = w_hid_planes[r * planes_d + p_idx].to_trits();
            let base = r * d + p_idx * 64;
            for k in 0..64 {
                w_hid_trits[base + k] = decoded[k].unwrap_or(0) as f32;
            }
        }
    }

    let mut scratch = Lut4Scratch::new(vocab);
    let mut logits = vec![0.0f32; vocab];
    let mut seq = prompt.to_vec();
    let sampler = AntiLoopSamplerConfig::default();

    for step in 0..steps {
        let start = seq.len().saturating_sub(window);
        let ctx = encode_causal_ssm_context(
            &seq[start..],
            embeddings_i8,
            embedding_scales,
            d,
            window,
        );
        let mut ctx_rot = ctx.clone();
        fwht_inplace(&mut ctx_rot)?;

        let mut hid = ctx;
        for r in 0..d {
            let wr = &w_hid_trits[r * d..(r + 1) * d];
            let mut acc = 0.0f32;
            for c in 0..d {
                acc += ctx_rot[c] * wr[c];
            }
            hid[r] += (acc * w_hid_scale).tanh() * 0.6;
        }
        fwht_inplace(&mut hid)?;

        tdot_lut4_batch_f32_into(w_lm_lut, &hid, 1, &mut scratch, &mut logits)?;
        for v in 0..vocab {
            logits[v] = logits[v] * w_lm_scales[v] + lm_bias[v];
        }
        highway.apply_with_hamming(&seq[start..], tokenizer, &mut logits);

        let next = sample_next_token_antiloop(&logits, &seq, &sampler, step as u64);
        seq.push(next);
    }

    debug_assert!(!has_repeated_ngram(&seq[prompt.len()..], 3));
    Ok(tokenizer.decode(&seq))
}

fn optimal_row_scale(w_row: &[f32], row_planes: &[TritPlane64], cols: usize) -> f32 {
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for (p_idx, p) in row_planes.iter().enumerate() {
        let trits = p.to_trits();
        let base = p_idx * 64;
        for k in 0..64 {
            if base + k < cols {
                let q = trits[k].unwrap_or(0) as f32;
                if q != 0.0 {
                    num += w_row[base + k] * q;
                    den += 1.0;
                }
            }
        }
    }
    if den <= 0.5 {
        0.05
    } else {
        (num / den).max(1e-4)
    }
}

fn optimal_matrix_scale(w: &[f32], planes: &[TritPlane64], rows: usize, cols: usize) -> f32 {
    let planes_per_row = cols.div_ceil(64);
    let mut sum = 0.0f32;
    for r in 0..rows {
        sum += optimal_row_scale(
            &w[r * cols..(r + 1) * cols],
            &planes[r * planes_per_row..(r + 1) * planes_per_row],
            cols,
        );
    }
    (sum / (rows.max(1) as f32)).max(1e-4)
}

#[inline]
fn cross_entropy_single(logits: &[f32], target: usize) -> f64 {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_e = 0.0f64;
    for &l in logits {
        sum_e += ((l - max_l) as f64).exp();
    }
    let log_prob = ((logits[target] - max_l) as f64) - sum_e.ln();
    -log_prob
}
