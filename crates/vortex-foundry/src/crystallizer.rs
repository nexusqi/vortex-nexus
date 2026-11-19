use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vortex_core::TritPlane64;

use crate::error::FoundryError;

/// Ternary quantization threshold derived via absmean scaling (`0.7 * mean(|w|)`).
#[inline]
pub fn absmean_threshold(weights: &[f32]) -> f32 {
    absmean_threshold_factor(weights, 0.7)
}

/// Absmean threshold with an explicit scale factor (higher `factor` => sparser ternary).
#[inline]
pub fn absmean_threshold_factor(weights: &[f32], factor: f32) -> f32 {
    if weights.is_empty() {
        return 0.0;
    }
    let abs_mean = weights.iter().map(|w| w.abs()).sum::<f32>() / (weights.len() as f32);
    factor.max(0.0) * abs_mean
}

/// Quantizes an `f32` vector into balanced ternary `{-1, 0, +1}` using threshold `tau`.
pub fn quantize_ternary(weights: &[f32], tau: f32) -> Vec<i8> {
    weights
        .iter()
        .map(|&w| {
            if w > tau {
                1i8
            } else if w < -tau {
                -1i8
            } else {
                0i8
            }
        })
        .collect()
}

/// Packs a slice of ternary values `{-1, 0, +1}` into `TritPlane64` blocks (64 lanes per plane).
pub fn pack_trits_to_planes(trits: &[i8]) -> Result<Vec<TritPlane64>, FoundryError> {
    let num_planes = trits.len().div_ceil(64);
    let mut planes = Vec::with_capacity(num_planes);
    for chunk in trits.chunks(64) {
        let mut buf = [0i8; 64];
        buf[..chunk.len()].copy_from_slice(chunk);
        planes.push(TritPlane64::from_trits(&buf)?);
    }
    Ok(planes)
}

/// Progressive Straight-Through Estimator (STE) crystallizer.
///
/// Maintains `f32` latent shadow weights *only* while training/distilling active hubs.
/// Once annealing reaches `alpha == 1.0`, `crystallize_and_drop()` emits compact
/// `TritPlane64` bitplanes and drops all `f32` shadow memory from RAM.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProgressiveSteCrystallizer {
    pub rows: usize,
    pub cols: usize,
    alpha: f32,
    latent_weights: Vec<f32>,
    tau_per_row: Vec<f32>,
}

impl ProgressiveSteCrystallizer {
    pub fn new(rows: usize, cols: usize, initial_latent: Vec<f32>) -> Result<Self, FoundryError> {
        if initial_latent.len() != rows * cols {
            return Err(FoundryError::DimensionMismatch {
                expected: rows * cols,
                actual: initial_latent.len(),
            });
        }
        let tau_per_row = initial_latent
            .chunks_exact(cols)
            .map(absmean_threshold)
            .collect();
        Ok(Self {
            rows,
            cols,
            alpha: 0.0,
            latent_weights: initial_latent,
            tau_per_row,
        })
    }

    #[inline]
    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    #[inline]
    pub fn latent_ram_bytes(&self) -> usize {
        self.latent_weights.len() * std::mem::size_of::<f32>()
    }

    /// Sets annealing factor `alpha` in `[0.0, 1.0]`.
    pub fn set_alpha(&mut self, alpha: f32) -> Result<(), FoundryError> {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(FoundryError::InvalidAlpha(alpha));
        }
        self.alpha = alpha;
        Ok(())
    }

    /// Computes effective blended weights: `w_eff = alpha * w_ternary + (1.0 - alpha) * w_latent`.
    pub fn effective_weights(&self) -> Vec<f32> {
        let mut eff = Vec::with_capacity(self.latent_weights.len());
        let alpha = self.alpha;
        let one_minus_alpha = 1.0 - alpha;

        for (row_idx, row) in self.latent_weights.chunks_exact(self.cols).enumerate() {
            let tau = self.tau_per_row[row_idx];
            for &w_lat in row {
                let w_tern = if w_lat > tau {
                    1.0f32
                } else if w_lat < -tau {
                    -1.0f32
                } else {
                    0.0f32
                };
                eff.push(alpha * w_tern + one_minus_alpha * w_lat);
            }
        }
        eff
    }

    /// Performs one Straight-Through Estimator (STE) distillation step towards `teacher_targets`
    /// while advancing `alpha(t)` from `0.0 -> 1.0`.
    ///
    /// Returns the mean-squared distillation error across the matrix.
    pub fn step_ste(
        &mut self,
        teacher_targets: &[f32],
        lr: f32,
        next_alpha: f32,
    ) -> Result<f32, FoundryError> {
        if teacher_targets.len() != self.latent_weights.len() {
            return Err(FoundryError::DimensionMismatch {
                expected: self.latent_weights.len(),
                actual: teacher_targets.len(),
            });
        }
        self.set_alpha(next_alpha)?;

        let eff = self.effective_weights();
        let inv_n = 1.0f32 / (eff.len().max(1) as f32);

        let mse: f32 = eff
            .par_iter()
            .zip(teacher_targets.par_iter())
            .map(|(&y_hat, &y)| {
                let diff = y_hat - y;
                diff * diff
            })
            .sum::<f32>()
            * inv_n;

        // STE gradient passes straight through quantization: dL/dw_latent ~= (w_eff - teacher)
        self.latent_weights
            .par_iter_mut()
            .zip(eff.par_iter().zip(teacher_targets.par_iter()))
            .for_each(|(w_lat, (&y_hat, &y))| {
                let grad = y_hat - y;
                *w_lat -= lr * grad;
            });

        // Refresh row absmean thresholds
        for (row_idx, row) in self.latent_weights.chunks_exact(self.cols).enumerate() {
            self.tau_per_row[row_idx] = absmean_threshold(row);
        }

        Ok(mse)
    }

    /// Consumes the metabolic trainer, drops all `f32` shadow weights from RAM,
    /// and returns pure crystallized `TritPlane64` blocks (packed row-by-row).
    pub fn crystallize_and_drop(self) -> Result<CrystallizedMatrix, FoundryError> {
        self.crystallize_and_drop_with_tau_scale(1.0)
    }

    /// Like [`Self::crystallize_and_drop`], but multiplies every row threshold by `tau_scale`
    /// (`> 1.0` keeps fewer non-zeros → higher block `ZSkip` after `SparsityColumnPermuter`).
    pub fn crystallize_and_drop_with_tau_scale(
        self,
        tau_scale: f32,
    ) -> Result<CrystallizedMatrix, FoundryError> {
        let planes_per_row = self.cols.div_ceil(64);
        let mut row_planes = Vec::with_capacity(self.rows * planes_per_row);
        let scale = tau_scale.max(1e-6);

        for (row_idx, row) in self.latent_weights.chunks_exact(self.cols).enumerate() {
            let tau = self.tau_per_row[row_idx] * scale;
            let trits = quantize_ternary(row, tau);
            let packed = pack_trits_to_planes(&trits)?;
            debug_assert_eq!(packed.len(), planes_per_row);
            row_planes.extend_from_slice(&packed);
        }

        // `self` (and its `latent_weights`) is dropped here when function returns.
        Ok(CrystallizedMatrix {
            rows: self.rows,
            cols: self.cols,
            planes_per_row,
            planes: row_planes,
        })
    }
}

/// Pure 2-bit ternary matrix with zero `f32` shadow overhead.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CrystallizedMatrix {
    pub rows: usize,
    pub cols: usize,
    pub planes_per_row: usize,
    pub planes: Vec<TritPlane64>,
}

impl CrystallizedMatrix {
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.planes.len() * std::mem::size_of::<TritPlane64>()
    }

    /// Evaluates a ternary dot product (`tdot_zskip_slice`) for row `row_idx`.
    pub fn eval_row(&self, row_idx: usize, inputs: &[TritPlane64]) -> Result<(i32, usize, bool), FoundryError> {
        if row_idx >= self.rows {
            return Err(FoundryError::DimensionMismatch {
                expected: self.rows,
                actual: row_idx + 1,
            });
        }
        let start = row_idx * self.planes_per_row;
        let end = start + self.planes_per_row;
        Ok(vortex_core::tdot_zskip_slice(&self.planes[start..end], inputs)?)
    }
}
