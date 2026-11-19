//! Chiral dual-hemisphere primitives: thesis / antithesis bitplanes and dissonance.

use crate::trit::TritPlane64;

/// Critic hemisphere twin: invert active signs while preserving sparsity topology.
///
/// `chiral_sign = (!w_sign) & w_nz` — orthogonal polarity on the same support mask.
#[inline]
pub fn chiral_twin(plane: TritPlane64) -> TritPlane64 {
    TritPlane64::new(plane.nz, (!plane.sign) & plane.nz)
}

/// Optional Hadamard-phase shift of the chiral twin (rotate active lanes by `shift` bits).
#[inline]
pub fn chiral_twin_phased(plane: TritPlane64, shift: u32) -> TritPlane64 {
    let twin = chiral_twin(plane);
    let s = shift & 63;
    if s == 0 {
        return twin;
    }
    let nz = twin.nz.rotate_left(s);
    let sign = (twin.sign.rotate_left(s)) & nz;
    TritPlane64::new(nz, sign)
}

/// Normalized Hamming dissonance between thesis and antithesis plane streams in `[0, 1]`.
///
/// `0` = perfect agreement on active topology+polarity; `1` = maximal chiral conflict.
pub fn chiral_dissonance_planes(thesis: &[TritPlane64], antithesis: &[TritPlane64]) -> f32 {
    let n = thesis.len().min(antithesis.len());
    if n == 0 {
        return 0.0;
    }
    let mut disagree = 0u64;
    let mut active = 0u64;
    for i in 0..n {
        let a = thesis[i];
        let b = antithesis[i];
        let support = a.nz | b.nz;
        active += support.count_ones() as u64;
        // Topology mismatch or polarity mismatch on shared support.
        let topo = a.nz ^ b.nz;
        let pol = (a.sign ^ b.sign) & (a.nz & b.nz);
        disagree += (topo | pol).count_ones() as u64;
    }
    if active == 0 {
        0.0
    } else {
        (disagree as f32) / (active as f32)
    }
}

/// Logit-space chiral dissonance: `1 - cos(thesis, antithesis)` clamped to `[0, 2]`.
pub fn chiral_dissonance_logits(thesis: &[f32], antithesis: &[f32]) -> f32 {
    let n = thesis.len().min(antithesis.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut n0 = 0.0f32;
    let mut n1 = 0.0f32;
    for i in 0..n {
        let a = thesis[i];
        let b = antithesis[i];
        dot += a * b;
        n0 += a * a;
        n1 += b * b;
    }
    let denom = (n0.sqrt() * n1.sqrt()).max(1e-9);
    let cos = (dot / denom).clamp(-1.0, 1.0);
    (1.0 - cos).clamp(0.0, 2.0)
}

/// Default System-2 reflection threshold for [`chiral_dissonance_logits`].
pub const CHIRAL_SYSTEM2_THRESHOLD: f32 = 0.35;

/// Applies a mild antithesis bias: flip the sign of every other logit channel (critic hemisphere).
pub fn antithesis_logits(thesis: &[f32]) -> Vec<f32> {
    thesis
        .iter()
        .enumerate()
        .map(|(i, &v)| if i % 2 == 0 { -v * 0.85 } else { v * 0.85 })
        .collect()
}
