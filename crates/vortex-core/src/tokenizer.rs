use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::CoreError;

/// Default domain-seeded subwords for Rust, NexusQI, and Vortex (bilingual RU/EN)
/// combined with UTF-8 byte fallback (`0..256`) and learned BPE merges (`256..vocab_size`).
const DOMAIN_SEEDS: &[&str] = &[
    "    ",
    "pub ",
    "fn ",
    "let ",
    "mut ",
    "struct ",
    "impl ",
    "enum ",
    "use ",
    "for ",
    "if ",
    "else ",
    "return ",
    "Result<",
    "Option<",
    "Vec<",
    "u64",
    "u32",
    "u16",
    "i32",
    "i16",
    "f32",
    "usize",
    "self",
    "&self",
    "&mut self",
    " -> ",
    " => ",
    "::",
    "()",
    "{\n",
    "}\n",
    "TritPlane64",
    "tdot_",
    "zskip_64",
    "zskip_slice",
    "lut4_batch",
    "VortexDaemon",
    "VortexResonanceEngine",
    "EpochArena",
    "HubDirectory",
    "GenesisRoot",
    "CoreIdentityVault",
    "LineageDag",
    "BLAKE3",
    "EpitaxialAppend",
    "LaserAnnealPatch",
    "TopologicalExcise",
    "SparsityColumnPermuter",
    "FractalCrystal",
    "ProgressiveSteCrystallizer",
    "DistilledContradictionHypergraph",
    "RustcMentor",
    "fwht_inplace",
    "Vortex",
    "NexusQI",
    "Zero-Skip",
    "Apple M3",
    "Вортекс",
    "Архитектура ",
    "Что такое ",
    "ядро",
    "кристалл",
    "эпох",
    "тернарн",
    "память",
    "безопасн",
    "забыван",
    "Александр",
    "Как работает ",
    "пропуск",
    "нулей",
    "ненулев",
    "плоскост",
    "битов",
    "шагов",
    "донор",
    "custom_kernel",
];

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BpeMergeRule {
    pub left: u16,
    pub right: u16,
    pub merged: u16,
}

/// Fast Subword/BPE tokenizer with UTF-8 byte fallback (`0..256`) and HuggingFace `tokenizer.json` loader.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(from = "VortexTokenizerRepr", into = "VortexTokenizerRepr")]
pub struct VortexTokenizer {
    /// Token ID -> raw UTF-8 bytes. IDs `0..256` are always raw single bytes (`0x00..=0xFF`).
    vocab: Vec<Vec<u8>>,
    /// Byte sequence -> Token ID for longest-prefix / exact lookup.
    token_to_id: HashMap<Vec<u8>, u16>,
    /// Ordered BPE merge rules applied during encoding.
    merges: Vec<BpeMergeRule>,
    /// Fast pair lookup: `(left, right) -> (rank, merged_id)`.
    merge_ranks: HashMap<(u16, u16), (usize, u16)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct VortexTokenizerRepr {
    vocab: Vec<Vec<u8>>,
    merges: Vec<BpeMergeRule>,
}

impl From<VortexTokenizer> for VortexTokenizerRepr {
    fn from(t: VortexTokenizer) -> Self {
        Self {
            vocab: t.vocab,
            merges: t.merges,
        }
    }
}

impl From<VortexTokenizerRepr> for VortexTokenizer {
    fn from(repr: VortexTokenizerRepr) -> Self {
        let mut token_to_id = HashMap::with_capacity(repr.vocab.len());
        for (id, bytes) in repr.vocab.iter().enumerate() {
            token_to_id.insert(bytes.clone(), id as u16);
        }
        let mut merge_ranks = HashMap::with_capacity(repr.merges.len());
        for (rank, m) in repr.merges.iter().enumerate() {
            merge_ranks.insert((m.left, m.right), (rank, m.merged));
        }
        Self {
            vocab: repr.vocab,
            token_to_id,
            merges: repr.merges,
            merge_ranks,
        }
    }
}

impl VortexTokenizer {
    /// Builds a pure byte-level base tokenizer (`vocab_size = 256`).
    pub fn byte_level() -> Self {
        let mut vocab = Vec::with_capacity(256);
        let mut token_to_id = HashMap::with_capacity(256);
        for b in 0u16..256 {
            let bytes = vec![b as u8];
            token_to_id.insert(bytes.clone(), b);
            vocab.push(bytes);
        }
        Self {
            vocab,
            token_to_id,
            merges: Vec::new(),
            merge_ranks: HashMap::new(),
        }
    }

    /// Trains a BPE/subword vocabulary up to `target_vocab_size` (e.g. `2048..4096`)
    /// from `corpus` bytes, pre-seeded with Rust & NexusQI/Vortex domain tokens.
    pub fn from_corpus(corpus: &[u8], target_vocab_size: usize) -> Self {
        let mut tok = Self::byte_level();
        let cap = target_vocab_size.clamp(256, u16::MAX as usize);

        // 1. Seed domain subwords deterministically
        for &seed in DOMAIN_SEEDS {
            if tok.vocab.len() >= cap {
                break;
            }
            let bytes = seed.as_bytes();
            if bytes.len() >= 2 && !tok.token_to_id.contains_key(bytes) {
                let id = tok.vocab.len() as u16;
                tok.vocab.push(bytes.to_vec());
                tok.token_to_id.insert(bytes.to_vec(), id);
            }
        }

        // Seed atomic 2-byte UTF-8 Cyrillic letters so generation never needs half-char splits
        for ch in ('а'..='я').chain('А'..='Я').chain(['ё', 'Ё']) {
            if tok.vocab.len() >= cap {
                break;
            }
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            let bytes = s.as_bytes();
            if !tok.token_to_id.contains_key(bytes) {
                let id = tok.vocab.len() as u16;
                tok.vocab.push(bytes.to_vec());
                tok.token_to_id.insert(bytes.to_vec(), id);
            }
        }

        // 2. Encode corpus with longest-prefix matching on seeded tokens, then run fast BPE merges
        let mut stream = tok.encode_greedy_longest(corpus);

        while tok.vocab.len() < cap && stream.len() >= 2 {
            // Count adjacent pairs (skip crossing newline boundaries to keep line structure crisp)
            let mut pair_counts: HashMap<(u16, u16), usize> = HashMap::new();
            for win in stream.windows(2) {
                let a = win[0];
                let b = win[1];
                // Keep tokens <= 24 bytes so subwords stay generalizable
                if tok.vocab[a as usize].len() + tok.vocab[b as usize].len() > 24 {
                    continue;
                }
                if tok.vocab[a as usize] == b"\n" && tok.vocab[b as usize] != b"\n" {
                    continue;
                }
                *pair_counts.entry((a, b)).or_insert(0) += 1;
            }

            let Some((&(best_a, best_b), &best_cnt)) = pair_counts
                .iter()
                .max_by(|(p1, c1), (p2, c2)| c1.cmp(c2).then_with(|| p2.cmp(p1)))
            else {
                break;
            };
            if best_cnt < 2 {
                break;
            }

            let mut merged_bytes = tok.vocab[best_a as usize].clone();
            merged_bytes.extend_from_slice(&tok.vocab[best_b as usize]);

            let merged_id = if let Some(&existing) = tok.token_to_id.get(&merged_bytes) {
                existing
            } else {
                let id = tok.vocab.len() as u16;
                tok.vocab.push(merged_bytes.clone());
                tok.token_to_id.insert(merged_bytes, id);
                id
            };

            let rank = tok.merges.len();
            tok.merges.push(BpeMergeRule {
                left: best_a,
                right: best_b,
                merged: merged_id,
            });
            tok.merge_ranks.insert((best_a, best_b), (rank, merged_id));

            // Replace occurrences in `stream`
            let mut next_stream = Vec::with_capacity(stream.len());
            let mut i = 0usize;
            while i < stream.len() {
                if i + 1 < stream.len() && stream[i] == best_a && stream[i + 1] == best_b {
                    next_stream.push(merged_id);
                    i += 2;
                } else {
                    next_stream.push(stream[i]);
                    i += 1;
                }
            }
            stream = next_stream;
        }

        tok
    }

    /// Loads a standard HuggingFace `tokenizer.json` file (supporting BPE `model.vocab` + `model.merges`
    /// and `added_tokens`, with byte fallback `0..256` preserved for lossless encoding).
    pub fn from_hf_tokenizer_json(path: &Path) -> Result<Self, CoreError> {
        let raw = fs::read_to_string(path)?;
        Self::from_hf_tokenizer_json_str(&raw)
    }

    /// Parses a HuggingFace `tokenizer.json` payload from an in-memory JSON string.
    pub fn from_hf_tokenizer_json_str(json_str: &str) -> Result<Self, CoreError> {
        let root: Value = serde_json::from_str(json_str).map_err(|e| {
            CoreError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("invalid tokenizer.json: {e}"),
            ))
        })?;

        let mut tok = Self::byte_level();
        let mut hf_str_to_id: HashMap<String, u16> = HashMap::new();

        // Read model.vocab object: { token_str: id }
        let mut sorted_vocab: BTreeMap<u64, String> = BTreeMap::new();
        if let Some(vocab_obj) = root
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(Value::as_object)
        {
            for (piece, id_val) in vocab_obj {
                if let Some(id) = id_val.as_u64() {
                    sorted_vocab.insert(id, piece.clone());
                }
            }
        }
        if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
            for entry in added {
                if let (Some(id), Some(content)) = (
                    entry.get("id").and_then(Value::as_u64),
                    entry.get("content").and_then(Value::as_str),
                ) {
                    sorted_vocab.insert(id, content.to_string());
                }
            }
        }

        for (_hf_id, piece) in sorted_vocab {
            if tok.vocab.len() >= u16::MAX as usize {
                break;
            }
            let decoded_piece = decode_hf_gpt2_piece(&piece);
            let id = if let Some(&existing) = tok.token_to_id.get(&decoded_piece) {
                existing
            } else {
                let new_id = tok.vocab.len() as u16;
                tok.vocab.push(decoded_piece.clone());
                tok.token_to_id.insert(decoded_piece, new_id);
                new_id
            };
            hf_str_to_id.insert(piece, id);
        }

        // Read model.merges: ["a b", ...] or [["a", "b"], ...]
        if let Some(merges_arr) = root
            .get("model")
            .and_then(|m| m.get("merges"))
            .and_then(Value::as_array)
        {
            for entry in merges_arr {
                let pair_opt = if let Some(s) = entry.as_str() {
                    s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string()))
                } else if let Some(arr) = entry.as_array() {
                    if arr.len() == 2 {
                        match (arr[0].as_str(), arr[1].as_str()) {
                            (Some(a), Some(b)) => Some((a.to_string(), b.to_string())),
                            _ => None,
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                let Some((a_str, b_str)) = pair_opt else {
                    continue;
                };
                let (Some(&left), Some(&right)) =
                    (hf_str_to_id.get(&a_str), hf_str_to_id.get(&b_str))
                else {
                    continue;
                };

                let mut combined = tok.vocab[left as usize].clone();
                combined.extend_from_slice(&tok.vocab[right as usize]);
                let merged = if let Some(&id) = tok.token_to_id.get(&combined) {
                    id
                } else if tok.vocab.len() < u16::MAX as usize {
                    let id = tok.vocab.len() as u16;
                    tok.vocab.push(combined.clone());
                    tok.token_to_id.insert(combined, id);
                    id
                } else {
                    continue;
                };

                let rank = tok.merges.len();
                tok.merges.push(BpeMergeRule {
                    left,
                    right,
                    merged,
                });
                tok.merge_ranks.insert((left, right), (rank, merged));
            }
        }

        Ok(tok)
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    #[inline]
    pub fn token_bytes(&self, id: u16) -> &[u8] {
        self.vocab
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn token_to_string_lossy(&self, id: u16) -> String {
        String::from_utf8_lossy(self.token_bytes(id)).into_owned()
    }

    /// Encodes arbitrary UTF-8 text into subword token IDs using longest seeded match + BPE merges.
    pub fn encode(&self, text: &str) -> Vec<u16> {
        self.encode_bytes(text.as_bytes())
    }

    /// Encodes raw bytes into subword token IDs losslessly.
    pub fn encode_bytes(&self, bytes: &[u8]) -> Vec<u16> {
        if bytes.is_empty() {
            return Vec::new();
        }
        let mut ids = self.encode_greedy_longest(bytes);
        if self.merge_ranks.is_empty() {
            return ids;
        }

        loop {
            let mut best_pos: Option<usize> = None;
            let mut best_rank = usize::MAX;
            let mut best_merged = 0u16;

            for i in 0..ids.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merge_ranks.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = Some(i);
                        best_merged = merged;
                    }
                }
            }

            let Some(pos) = best_pos else {
                break;
            };
            ids[pos] = best_merged;
            ids.remove(pos + 1);
        }

        ids
    }

    /// Decodes a sequence of token IDs back into a UTF-8 string losslessly.
    pub fn decode(&self, ids: &[u16]) -> String {
        let bytes = self.decode_bytes(ids);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decodes a sequence of token IDs into raw bytes.
    pub fn decode_bytes(&self, ids: &[u16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id));
        }
        bytes
    }

    /// Masks logits of tokens that would break UTF-8 encoding or emit invalid control bytes,
    /// ensuring generated Cyrillic/English/Rust output never produces U+FFFD replacement chars.
    pub fn mask_invalid_utf8_logits(&self, prefix_bytes: &[u8], logits: &mut [f32]) {
        let need_cont = trailing_utf8_needed(prefix_bytes);
        for (id, slot) in logits.iter_mut().enumerate() {
            if !slot.is_finite() {
                continue;
            }
            let tb = self.token_bytes(id as u16);
            if tb.is_empty() {
                *slot = f32::NEG_INFINITY;
                continue;
            }
            if need_cont > 0 {
                // Must start with UTF-8 continuation bytes (0x80..=0xBF) matching the remaining sequence
                let ok_cont = tb.len() >= need_cont
                    && tb[..need_cont].iter().all(|&b| (0x80..=0xBF).contains(&b))
                    && std::str::from_utf8(&tb[need_cont..]).is_ok();
                if !ok_cont {
                    *slot = f32::NEG_INFINITY;
                }
            } else {
                // Clean UTF-8 boundary: forbid incomplete UTF-8 chunks, orphan continuation bytes,
                // and non-printable ASCII control chars.
                let first = tb[0];
                if first < 32 && first != b'\n' && first != b'\t' {
                    *slot = f32::NEG_INFINITY;
                    continue;
                }
                if first == 0x7F || std::str::from_utf8(tb).is_err() {
                    *slot = f32::NEG_INFINITY;
                }
            }
        }
    }

    fn encode_greedy_longest(&self, bytes: &[u8]) -> Vec<u16> {
        let mut ids = Vec::with_capacity(bytes.len());
        let mut i = 0usize;
        let max_len = 24usize;
        while i < bytes.len() {
            let limit = (bytes.len() - i).min(max_len);
            let mut matched = None;
            for len in (2..=limit).rev() {
                if let Some(&id) = self.token_to_id.get(&bytes[i..i + len]) {
                    matched = Some((id, len));
                    break;
                }
            }
            if let Some((id, len)) = matched {
                ids.push(id);
                i += len;
            } else {
                ids.push(bytes[i] as u16);
                i += 1;
            }
        }
        ids
    }
}

fn decode_hf_gpt2_piece(piece: &str) -> Vec<u8> {
    // Handle common HuggingFace byte-level BPE space marker 'Ġ' (U+0120) and newline marker 'Ċ' (U+010A)
    let normalized = piece.replace('\u{0120}', " ").replace('\u{010A}', "\n");
    normalized.into_bytes()
}

pub fn trailing_utf8_needed(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    // Inspect at most the last 3 bytes for an incomplete multi-byte UTF-8 sequence
    let check_from = bytes.len().saturating_sub(3);
    for start in (check_from..bytes.len()).rev() {
        let b = bytes[start];
        if b < 0x80 {
            return 0;
        }
        if (0xC2..=0xDF).contains(&b) {
            let have = bytes.len() - start;
            return if have < 2 { 2 - have } else { 0 };
        }
        if (0xE0..=0xEF).contains(&b) {
            let have = bytes.len() - start;
            return if have < 3 { 3 - have } else { 0 };
        }
        if (0xF0..=0xF4).contains(&b) {
            let have = bytes.len() - start;
            return if have < 4 { 4 - have } else { 0 };
        }
    }
    0
}
