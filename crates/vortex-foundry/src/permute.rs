use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vortex_core::TritPlane64;

use crate::crystallizer::CrystallizedMatrix;
use crate::error::FoundryError;

/// Reversible column permutation clustering sparse/zero-heavy coordinates into shared
/// 64-lane `TritPlane64` words so `tdot_zskip_slice` skips entire 64-bit blocks.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SparsityColumnPermuter {
    /// Forward mapping: `permuted_col = k` reads from `original_col = perm_idx[k]`.
    pub perm_idx: Vec<u16>,
    /// Inverse mapping: `original_col = c` maps to `permuted_col = inv_perm[c]`.
    pub inv_perm: Vec<u16>,
    pub cols: usize,
    pub planes_per_row: usize,
}

impl SparsityColumnPermuter {
    /// Builds a sparsity-clustering permutation from a crystallized `[rows, cols]` matrix.
    ///
    /// Columns are ranked by descending zero count (`nz == 0` across rows) with a coarse
    /// co-sparsity signature tie-breaker so sparse columns co-locate into the same 64-bit words.
    pub fn fit(matrix: &CrystallizedMatrix) -> Result<Self, FoundryError> {
        let cols = matrix.cols;
        let rows = matrix.rows;
        let planes_per_row = matrix.planes_per_row;
        if cols > (u16::MAX as usize) {
            return Err(FoundryError::DimensionMismatch {
                expected: u16::MAX as usize,
                actual: cols,
            });
        }
        if matrix.planes.len() != rows * planes_per_row {
            return Err(FoundryError::DimensionMismatch {
                expected: rows * planes_per_row,
                actual: matrix.planes.len(),
            });
        }

        let mut zero_counts = vec![0usize; cols];
        let mut bucket_sig = vec![0u64; cols];
        let bucket_stride = (rows / 16).max(1);

        for r in 0..rows {
            let row_planes = &matrix.planes[r * planes_per_row..(r + 1) * planes_per_row];
            let bucket_bit = 1u64 << ((r / bucket_stride).min(63));
            for (p_idx, plane) in row_planes.iter().enumerate() {
                let base_c = p_idx * 64;
                let limit = (cols - base_c).min(64);
                let zero_mask = !plane.nz;
                for lane in 0..limit {
                    if ((zero_mask >> lane) & 1) != 0 {
                        zero_counts[base_c + lane] += 1;
                    } else {
                        bucket_sig[base_c + lane] |= bucket_bit;
                    }
                }
            }
        }

        let mut order: Vec<usize> = (0..cols).collect();
        // Sort descending by zero_count so the sparsest coordinates pack together into contiguous
        // 64-bit blocks, and tie-break by active-row signature so remaining non-zeros also cluster.
        order.sort_by(|&a, &b| {
            zero_counts[b]
                .cmp(&zero_counts[a])
                .then_with(|| bucket_sig[a].cmp(&bucket_sig[b]))
                .then_with(|| a.cmp(&b))
        });

        let perm_idx: Vec<u16> = order.iter().map(|&c| c as u16).collect();
        let mut inv_perm = vec![0u16; cols];
        for (new_c, &old_c) in perm_idx.iter().enumerate() {
            inv_perm[old_c as usize] = new_c as u16;
        }

        Ok(Self {
            perm_idx,
            inv_perm,
            cols,
            planes_per_row,
        })
    }

    /// Fits a joint sparsity permutation considering both a weight matrix `W` and a representative
    /// ternary activation probe `x_planes` (or batch of probes), clustering lanes where `w_nz & x_nz == 0`.
    pub fn fit_joint(
        matrix: &CrystallizedMatrix,
        probe_planes: &[TritPlane64],
    ) -> Result<Self, FoundryError> {
        if probe_planes.len() != matrix.planes_per_row {
            return Err(FoundryError::DimensionMismatch {
                expected: matrix.planes_per_row,
                actual: probe_planes.len(),
            });
        }

        let cols = matrix.cols;
        let rows = matrix.rows;
        let planes_per_row = matrix.planes_per_row;
        let mut probe_active = vec![false; cols];
        for (p_idx, p) in probe_planes.iter().enumerate() {
            let base = p_idx * 64;
            let limit = (cols - base).min(64);
            for lane in 0..limit {
                probe_active[base + lane] = ((p.nz >> lane) & 1) != 0;
            }
        }

        let mut joint_skip_counts = vec![0usize; cols];
        let mut w_zero_counts = vec![0usize; cols];

        for r in 0..rows {
            let row_planes = &matrix.planes[r * planes_per_row..(r + 1) * planes_per_row];
            for (p_idx, plane) in row_planes.iter().enumerate() {
                let base = p_idx * 64;
                let limit = (cols - base).min(64);
                for lane in 0..limit {
                    let c = base + lane;
                    let w_active = ((plane.nz >> lane) & 1) != 0;
                    if !w_active {
                        w_zero_counts[c] += 1;
                    }
                    if !(w_active && probe_active[c]) {
                        joint_skip_counts[c] += 1;
                    }
                }
            }
        }

        let mut order: Vec<usize> = (0..cols).collect();
        order.sort_by(|&a, &b| {
            probe_active[a]
                .cmp(&probe_active[b])
                .then_with(|| joint_skip_counts[b].cmp(&joint_skip_counts[a]))
                .then_with(|| w_zero_counts[b].cmp(&w_zero_counts[a]))
                .then_with(|| a.cmp(&b))
        });

        let perm_idx: Vec<u16> = order.iter().map(|&c| c as u16).collect();
        let mut inv_perm = vec![0u16; cols];
        for (new_c, &old_c) in perm_idx.iter().enumerate() {
            inv_perm[old_c as usize] = new_c as u16;
        }

        Ok(Self {
            perm_idx,
            inv_perm,
            cols,
            planes_per_row,
        })
    }

    /// Permutes every row of a [`CrystallizedMatrix`] according to `perm_idx`.
    pub fn permute_matrix(
        &self,
        matrix: &CrystallizedMatrix,
    ) -> Result<CrystallizedMatrix, FoundryError> {
        if matrix.cols != self.cols || matrix.planes_per_row != self.planes_per_row {
            return Err(FoundryError::DimensionMismatch {
                expected: self.cols,
                actual: matrix.cols,
            });
        }

        let permuted_planes: Vec<TritPlane64> = matrix
            .planes
            .par_chunks_exact(self.planes_per_row)
            .flat_map(|row_planes| self.permute_row_planes_unchecked(row_planes))
            .collect();

        Ok(CrystallizedMatrix {
            rows: matrix.rows,
            cols: matrix.cols,
            planes_per_row: matrix.planes_per_row,
            planes: permuted_planes,
        })
    }

    /// Permutes a single `planes_per_row` ternary activation vector using `perm_idx`.
    pub fn permute_planes(&self, planes: &[TritPlane64]) -> Result<Vec<TritPlane64>, FoundryError> {
        if planes.len() != self.planes_per_row {
            return Err(FoundryError::DimensionMismatch {
                expected: self.planes_per_row,
                actual: planes.len(),
            });
        }
        Ok(self.permute_row_planes_unchecked(planes))
    }

    /// Restores a permuted `planes_per_row` vector back to canonical column order via `inv_perm`.
    pub fn unpermute_planes(&self, planes: &[TritPlane64]) -> Result<Vec<TritPlane64>, FoundryError> {
        if planes.len() != self.planes_per_row {
            return Err(FoundryError::DimensionMismatch {
                expected: self.planes_per_row,
                actual: planes.len(),
            });
        }
        let mut out = vec![TritPlane64::ZERO; self.planes_per_row];
        for new_c in 0..self.cols {
            let src_p = new_c / 64;
            let src_bit = new_c % 64;
            let src_plane = planes[src_p];
            let is_nz = ((src_plane.nz >> src_bit) & 1) != 0;
            if is_nz {
                let is_neg = ((src_plane.sign >> src_bit) & 1) != 0;
                let orig_c = self.perm_idx[new_c] as usize;
                let dst_p = orig_c / 64;
                let dst_bit = orig_c % 64;
                let mask = 1u64 << dst_bit;
                out[dst_p].nz |= mask;
                if is_neg {
                    out[dst_p].sign |= mask;
                }
            }
        }
        Ok(out)
    }

    /// Permutes a continuous `f32` activation vector (`len == cols`) according to `perm_idx`.
    pub fn permute_f32(&self, vec: &[f32]) -> Result<Vec<f32>, FoundryError> {
        if vec.len() != self.cols {
            return Err(FoundryError::DimensionMismatch {
                expected: self.cols,
                actual: vec.len(),
            });
        }
        Ok(self.perm_idx.iter().map(|&orig| vec[orig as usize]).collect())
    }

    fn permute_row_planes_unchecked(&self, src_planes: &[TritPlane64]) -> Vec<TritPlane64> {
        let mut out = vec![TritPlane64::ZERO; self.planes_per_row];
        for (new_c, &orig_u16) in self.perm_idx.iter().enumerate() {
            let orig_c = orig_u16 as usize;
            let src_p = orig_c / 64;
            let src_bit = orig_c % 64;
            let src_plane = src_planes[src_p];
            if ((src_plane.nz >> src_bit) & 1) != 0 {
                let dst_p = new_c / 64;
                let dst_bit = new_c % 64;
                let mask = 1u64 << dst_bit;
                out[dst_p].nz |= mask;
                if ((src_plane.sign >> src_bit) & 1) != 0 {
                    out[dst_p].sign |= mask;
                }
            }
        }
        out
    }
}
