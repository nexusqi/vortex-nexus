use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use vortex_core::TritPlane64;

use crate::error::FoundryError;

/// Sentinel `fractal_seed_id` meaning the plane is stored in [`FractalCrystal::inline_blocks`].
pub const FRACTAL_INLINE_SEED: u16 = u16::MAX;

/// Compact reference to a canonical fractal seed block (or an inline unique plane).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FractalBlockRef {
    pub fractal_seed_id: u16,
    pub sign_xor_mask: u64,
    /// When true, reconstruct from the chiral twin of the seed (`sign = (!seed.sign) & nz`).
    #[serde(default)]
    pub invert_sign: bool,
    /// Index into [`FractalCrystal::inline_blocks`] when `fractal_seed_id == FRACTAL_INLINE_SEED`.
    #[serde(default)]
    pub inline_index: u16,
}

/// Policy for dream / compaction-oriented fractal encoding.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FractalCompressPolicy {
    /// Only topologies seen at least this many times enter the seed dictionary.
    pub min_ref_count: u32,
    /// Map `P` and chiral `-P` (`sign ^ nz`) onto one seed via `invert_sign`.
    pub chiral_canonical: bool,
}

impl Default for FractalCompressPolicy {
    fn default() -> Self {
        Self {
            min_ref_count: 1,
            chiral_canonical: false,
        }
    }
}

impl FractalCompressPolicy {
    /// Dream compaction: shared seeds only, chiral twins share one entry.
    pub fn dream_compact() -> Self {
        Self {
            min_ref_count: 2,
            chiral_canonical: true,
        }
    }
}

/// Compressed representation of a set of `TritPlane64` blocks via fractal self-similarity.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FractalCrystal {
    pub seeds: Vec<TritPlane64>,
    pub refs: Vec<FractalBlockRef>,
    /// Unique (`ref_count < min`) planes stored inline — never inflate the seed dictionary.
    #[serde(default)]
    pub inline_blocks: Vec<TritPlane64>,
}

fn chiral_sign(nz: u64, sign: u64) -> u64 {
    (!sign) & nz
}

/// Canonical polarity for a topology: prefer the sign word that is lexicographically smaller.
fn canonicalize_polarity(nz: u64, sign: u64) -> (u64, bool) {
    let s = sign & nz;
    let c = chiral_sign(nz, s);
    if s <= c {
        (s, false)
    } else {
        (c, true)
    }
}

impl FractalCrystal {
    /// Legacy streaming compress: every unique `nz` becomes a seed (saturates at `u16::MAX`).
    pub fn compress(planes: &[TritPlane64]) -> Result<Self, FoundryError> {
        Self::compress_with_policy(planes, FractalCompressPolicy::default())
    }

    /// Dream-oriented compact compress (`min_ref_count >= 2`, chiral canonical seeds).
    pub fn compress_compact(planes: &[TritPlane64]) -> Result<Self, FoundryError> {
        Self::compress_with_policy(planes, FractalCompressPolicy::dream_compact())
    }

    /// Compresses planes under an explicit dictionary policy.
    pub fn compress_with_policy(
        planes: &[TritPlane64],
        policy: FractalCompressPolicy,
    ) -> Result<Self, FoundryError> {
        if planes.is_empty() {
            return Ok(Self {
                seeds: Vec::new(),
                refs: Vec::new(),
                inline_blocks: Vec::new(),
            });
        }

        // Pass 1: frequency of canonical (nz, canon_sign) keys.
        let mut counts: HashMap<(u64, u64), u32> = HashMap::new();
        for &plane in planes {
            let nz = plane.nz;
            let sign = plane.sign & nz;
            let (canon_sign, _) = if policy.chiral_canonical {
                canonicalize_polarity(nz, sign)
            } else {
                (sign, false)
            };
            *counts.entry((nz, canon_sign)).or_insert(0) += 1;
        }

        // Pass 2: allocate seeds only for keys meeting min_ref_count.
        let mut seeds: Vec<TritPlane64> = Vec::new();
        let mut key_to_seed: HashMap<(u64, u64), u16> = HashMap::new();
        for (&(nz, canon_sign), &cnt) in &counts {
            if cnt >= policy.min_ref_count && seeds.len() < FRACTAL_INLINE_SEED as usize {
                let seed_id = seeds.len() as u16;
                let canonical = TritPlane64::checked_new(nz, canon_sign)?;
                seeds.push(canonical);
                key_to_seed.insert((nz, canon_sign), seed_id);
            }
        }

        // Pass 3: emit refs (seed or inline).
        let mut refs = Vec::with_capacity(planes.len());
        let mut inline_blocks: Vec<TritPlane64> = Vec::new();
        // For legacy min_ref_count==1 path without chiral: also allow late seed insert like old code.
        let allow_late_seed = policy.min_ref_count <= 1 && !policy.chiral_canonical;

        for &plane in planes {
            let nz = plane.nz;
            let sign = plane.sign & nz;
            let (canon_sign, invert_needed) = if policy.chiral_canonical {
                canonicalize_polarity(nz, sign)
            } else {
                (sign, false)
            };
            let key = (nz, canon_sign);

            if let Some(&seed_id) = key_to_seed.get(&key) {
                let seed = seeds[seed_id as usize];
                // Reconstruct path: start from seed (or chiral twin), then XOR residual mask.
                let base_sign = if invert_needed {
                    chiral_sign(seed.nz, seed.sign)
                } else {
                    seed.sign
                };
                let sign_xor_mask = (base_sign ^ sign) & nz;
                refs.push(FractalBlockRef {
                    fractal_seed_id: seed_id,
                    sign_xor_mask,
                    invert_sign: invert_needed,
                    inline_index: 0,
                });
            } else if allow_late_seed && seeds.len() < FRACTAL_INLINE_SEED as usize {
                let seed_id = seeds.len() as u16;
                let canonical = TritPlane64::checked_new(nz, sign)?;
                seeds.push(canonical);
                key_to_seed.insert(key, seed_id);
                refs.push(FractalBlockRef {
                    fractal_seed_id: seed_id,
                    sign_xor_mask: 0,
                    invert_sign: false,
                    inline_index: 0,
                });
            } else if allow_late_seed && !seeds.is_empty() {
                // Dictionary saturated: best-effort seed 0.
                let seed = seeds[0];
                let sign_xor_mask = (seed.sign ^ sign) & seed.nz;
                refs.push(FractalBlockRef {
                    fractal_seed_id: 0,
                    sign_xor_mask,
                    invert_sign: false,
                    inline_index: 0,
                });
            } else {
                // Unique plane: store inline (exact, lossless).
                if inline_blocks.len() >= u16::MAX as usize {
                    return Err(FoundryError::SeedDictionaryOverflow {
                        count: inline_blocks.len(),
                    });
                }
                let inline_index = inline_blocks.len() as u16;
                inline_blocks.push(TritPlane64::checked_new(nz, sign)?);
                refs.push(FractalBlockRef {
                    fractal_seed_id: FRACTAL_INLINE_SEED,
                    sign_xor_mask: 0,
                    invert_sign: false,
                    inline_index,
                });
            }
        }

        if seeds.is_empty() && inline_blocks.is_empty() && !planes.is_empty() {
            return Err(FoundryError::SeedDictionaryOverflow { count: 0 });
        }

        Ok(Self {
            seeds,
            refs,
            inline_blocks,
        })
    }

    /// Reconstructs a single `TritPlane64` block on demand.
    #[inline]
    pub fn reconstruct_block(&self, block_idx: usize) -> Result<TritPlane64, FoundryError> {
        let r = self
            .refs
            .get(block_idx)
            .ok_or(FoundryError::DimensionMismatch {
                expected: self.refs.len(),
                actual: block_idx + 1,
            })?;
        if r.fractal_seed_id == FRACTAL_INLINE_SEED {
            return self
                .inline_blocks
                .get(r.inline_index as usize)
                .copied()
                .ok_or(FoundryError::UnknownFractalSeed(r.inline_index));
        }
        let seed = self
            .seeds
            .get(r.fractal_seed_id as usize)
            .ok_or(FoundryError::UnknownFractalSeed(r.fractal_seed_id))?;
        let base = if r.invert_sign {
            chiral_sign(seed.nz, seed.sign)
        } else {
            seed.sign
        };
        let sign = (base ^ r.sign_xor_mask) & seed.nz;
        Ok(TritPlane64::new(seed.nz, sign))
    }

    pub fn decompress_all(&self) -> Result<Vec<TritPlane64>, FoundryError> {
        (0..self.refs.len())
            .map(|i| self.reconstruct_block(i))
            .collect()
    }

    pub fn deduplication_factor(&self) -> f32 {
        let denom = (self.seeds.len() + self.inline_blocks.len()).max(1) as f32;
        (self.refs.len() as f32) / denom
    }

    /// Logical footprint without double-counting inline planes:
    /// `seeds×16 + inline×16 + seed_refs×10` (inline refs add no extra payload).
    pub fn compressed_bytes(&self) -> usize {
        let seed_refs = self
            .refs
            .iter()
            .filter(|r| r.fractal_seed_id != FRACTAL_INLINE_SEED)
            .count();
        self.seeds.len() * 16 + self.inline_blocks.len() * 16 + seed_refs * 10
    }

    pub fn raw_ternary_bytes(&self) -> usize {
        self.refs.len() * 16
    }

    /// Footprint used for dream accounting: never reports larger than the raw trit stream.
    pub fn effective_footprint_bytes(&self) -> usize {
        self.compressed_bytes().min(self.raw_ternary_bytes())
    }

    /// True when the encoding is strictly smaller than raw trit planes.
    pub fn saves_bytes(&self) -> bool {
        self.compressed_bytes() < self.raw_ternary_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_keeps_singletons_inline_and_folds_duplicates() {
        let a = TritPlane64::new(0x0F0F, 0x0101);
        let b = TritPlane64::new(0x0F0F, 0x0101);
        let c = TritPlane64::new(0xFFFF, 0x00FF); // unique
        let planes = vec![a, b, c, a];
        let frac = FractalCrystal::compress_compact(&planes).unwrap();
        assert_eq!(frac.decompress_all().unwrap(), planes);
        assert_eq!(frac.seeds.len(), 1); // only 0x0F0F repeated
        assert_eq!(frac.inline_blocks.len(), 1);
        assert!(frac.effective_footprint_bytes() <= planes.len() * 16);
        // Heavy duplication must strictly save.
        let many = vec![a; 32];
        let fat = FractalCrystal::compress_compact(&many).unwrap();
        assert!(fat.saves_bytes());
        assert_eq!(fat.decompress_all().unwrap(), many);
    }

    #[test]
    fn chiral_twins_share_one_seed() {
        let p = TritPlane64::new(0xFF00, 0x0F00);
        let twin = TritPlane64::new(0xFF00, (!0x0F00) & 0xFF00);
        let planes = vec![p, twin, p, twin];
        let frac = FractalCrystal::compress_compact(&planes).unwrap();
        assert_eq!(frac.decompress_all().unwrap(), planes);
        assert_eq!(frac.seeds.len(), 1);
        assert!(frac.refs.iter().any(|r| r.invert_sign));
    }
}
