use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::trit::TritPlane64;

/// Number of 4-trit nibbles in one 64-lane `TritPlane64`.
pub const NIBBLES_PER_PLANE: usize = 16;
/// Number of distinct 4-trit ternary weight combinations ($3^4 = 81$).
pub const LUT4_STATES: usize = 81;

const B_TILE: usize = 64;
const G_TILE: usize = 16; // 16 * 81 * 64 * 1 B = 82,944 B -> fits in M3 128 KB L1D; 16 * 4 = 64 <= i8::MAX!

/// Pre-packed 2-bit-equivalent base-3 nibble weight table for T-MAC 4-trit LUT batch inference.
///
/// Stores one `u8` index in `0..81` per 4 consecutive ternary weights (`16` bytes per `TritPlane64`),
/// matching `TritPlane64`'s 16-byte footprint while eliminating runtime bit-unpacking on large batches.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Lut4WeightTable {
    pub rows: usize,
    pub planes_per_row: usize,
    /// Row-major packed base-3 indices: length = `rows * planes_per_row * 16`.
    pub codes: Vec<u8>,
}

impl Lut4WeightTable {
    /// Compiles a row-major slice of `TritPlane64` weights (`rows * planes_per_row`) into a
    /// `Lut4WeightTable`. Rejects any reserved hardware trap bit (`nz == 0 && sign == 1`).
    pub fn from_planes(
        planes: &[TritPlane64],
        rows: usize,
        planes_per_row: usize,
    ) -> Result<Self, CoreError> {
        let expected = rows.checked_mul(planes_per_row).unwrap_or(0);
        if planes.len() != expected {
            return Err(CoreError::LengthMismatch {
                weights: planes.len(),
                states: expected,
            });
        }

        let mut codes = Vec::with_capacity(planes.len() * NIBBLES_PER_PLANE);
        for plane in planes {
            let trap = plane.trap_mask();
            if trap != 0 {
                return Err(CoreError::HardwareTrapDetected { lane_mask: trap });
            }
            for nib in 0..NIBBLES_PER_PLANE {
                let shift = nib * 4;
                let nz4 = (plane.nz >> shift) & 0xF;
                let sign4 = (plane.sign >> shift) & 0xF;
                codes.push(encode_4trit_nibble(nz4 as u8, sign4 as u8));
            }
        }

        Ok(Self {
            rows,
            planes_per_row,
            codes,
        })
    }

    #[inline]
    pub fn groups_per_row(&self) -> usize {
        self.planes_per_row * NIBBLES_PER_PLANE
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.codes.len()
    }
}

/// Reusable L1-cache-friendly scratch buffers for zero-allocation `tdot_lut4_batch*` calls.
pub struct Lut4Scratch {
    lut_i8: Vec<i8>,
    tile_acc_i8: Vec<i8>,
    acc_i32: Vec<i32>,
    lut_f32: Vec<f32>,
    acc_f32: Vec<f32>,
}

impl Default for Lut4Scratch {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Lut4Scratch {
    pub fn new(rows: usize) -> Self {
        Self {
            lut_i8: vec![0i8; G_TILE * LUT4_STATES * B_TILE],
            tile_acc_i8: vec![0i8; rows * B_TILE],
            acc_i32: vec![0i32; rows * B_TILE],
            lut_f32: vec![0.0f32; 8 * LUT4_STATES * B_TILE],
            acc_f32: vec![0.0f32; rows * B_TILE],
        }
    }

    fn ensure_rows(&mut self, rows: usize) {
        let needed = rows * B_TILE;
        if self.tile_acc_i8.len() < needed {
            self.tile_acc_i8.resize(needed, 0);
        }
        if self.acc_i32.len() < needed {
            self.acc_i32.resize(needed, 0);
        }
        if self.acc_f32.len() < needed {
            self.acc_f32.resize(needed, 0.0);
        }
    }
}

#[inline]
fn encode_4trit_nibble(nz4: u8, sign4: u8) -> u8 {
    const POW3: [u8; 4] = [1, 3, 9, 27];
    let mut code = 0u8;
    for k in 0..4 {
        let bit = 1u8 << k;
        let d = if (nz4 & bit) == 0 {
            1u8
        } else if (sign4 & bit) == 0 {
            2u8
        } else {
            0u8
        };
        code += d * POW3[k];
    }
    code
}

/// Evaluates batched ternary matrix multiplication `out[b * rows + r] = dot(W[r], X[b])`
/// using the T-MAC 4-trit Look-Up Table algorithm.
pub fn tdot_lut4_batch(
    weights: &Lut4WeightTable,
    states: &[TritPlane64],
    batch_size: usize,
) -> Result<Vec<i32>, CoreError> {
    let mut scratch = Lut4Scratch::new(weights.rows);
    let mut out = vec![0i32; batch_size * weights.rows];
    tdot_lut4_batch_into(weights, states, batch_size, &mut scratch, &mut out)?;
    Ok(out)
}

/// Zero-allocation version of [`tdot_lut4_batch`] using a caller-owned [`Lut4Scratch`].
pub fn tdot_lut4_batch_into(
    weights: &Lut4WeightTable,
    states: &[TritPlane64],
    batch_size: usize,
    scratch: &mut Lut4Scratch,
    out: &mut [i32],
) -> Result<(), CoreError> {
    let expected_states = batch_size.checked_mul(weights.planes_per_row).unwrap_or(0);
    if states.len() != expected_states {
        return Err(CoreError::LengthMismatch {
            weights: expected_states,
            states: states.len(),
        });
    }
    if out.len() != batch_size * weights.rows {
        return Err(CoreError::LengthMismatch {
            weights: batch_size * weights.rows,
            states: out.len(),
        });
    }

    for s in states {
        let trap = s.trap_mask();
        if trap != 0 {
            return Err(CoreError::HardwareTrapDetected { lane_mask: trap });
        }
    }

    let rows = weights.rows;
    let planes_per_row = weights.planes_per_row;
    let groups_per_row = weights.groups_per_row();
    if rows == 0 || batch_size == 0 || planes_per_row == 0 {
        out.fill(0);
        return Ok(());
    }

    scratch.ensure_rows(rows);
    let lut_tile = &mut scratch.lut_i8;
    let tile_acc = &mut scratch.tile_acc_i8;
    let acc_i32 = &mut scratch.acc_i32;

    for b_start in (0..batch_size).step_by(B_TILE) {
        let b_len = (batch_size - b_start).min(B_TILE);
        acc_i32[..rows * B_TILE].fill(0);

        for g_start in (0..groups_per_row).step_by(G_TILE) {
            let g_len = (groups_per_row - g_start).min(G_TILE);
            tile_acc[..rows * B_TILE].fill(0);

            // 1. Build 81-entry 4-trit i8 LUTs (64 bytes/entry = 1 Apple M3 cache line)
            for g_local in 0..g_len {
                let g_abs = g_start + g_local;
                let plane_idx = g_abs / NIBBLES_PER_PLANE;
                let nib_shift = (g_abs % NIBBLES_PER_PLANE) * 4;

                let mut x0 = [0i8; B_TILE];
                let mut x1 = [0i8; B_TILE];
                let mut x2 = [0i8; B_TILE];
                let mut x3 = [0i8; B_TILE];

                for b_local in 0..b_len {
                    let s = states[(b_start + b_local) * planes_per_row + plane_idx];
                    let nz4 = ((s.nz >> nib_shift) & 0xF) as u8;
                    let sg4 = ((s.sign >> nib_shift) & 0xF) as u8;
                    x0[b_local] = decode_lane_i8(nz4, sg4, 0);
                    x1[b_local] = decode_lane_i8(nz4, sg4, 1);
                    x2[b_local] = decode_lane_i8(nz4, sg4, 2);
                    x3[b_local] = decode_lane_i8(nz4, sg4, 3);
                }

                let lut_group =
                    &mut lut_tile[g_local * LUT4_STATES * B_TILE..(g_local + 1) * LUT4_STATES * B_TILE];
                build_lut4_group_i8(lut_group, b_len, &x0, &x1, &x2, &x3);
            }

            // 2. Accumulate in 64-byte i8 NEON slices (16x i8 per instruction!), widen once per G_TILE
            for r in 0..rows {
                let row_codes =
                    &weights.codes[r * groups_per_row + g_start..r * groups_per_row + g_start + g_len];
                let t_row = &mut tile_acc[r * B_TILE..(r + 1) * B_TILE];

                for (g_local, &code) in row_codes.iter().enumerate() {
                    let lut_base = (g_local * LUT4_STATES + (code as usize)) * B_TILE;
                    let lut_vec = &lut_tile[lut_base..lut_base + B_TILE];
                    if b_len == B_TILE {
                        for k in 0..B_TILE {
                            t_row[k] += lut_vec[k];
                        }
                    } else {
                        for k in 0..b_len {
                            t_row[k] += lut_vec[k];
                        }
                    }
                }

                let a_row = &mut acc_i32[r * B_TILE..(r + 1) * B_TILE];
                if b_len == B_TILE {
                    for k in 0..B_TILE {
                        a_row[k] += t_row[k] as i32;
                    }
                } else {
                    for k in 0..b_len {
                        a_row[k] += t_row[k] as i32;
                    }
                }
            }
        }

        for r in 0..rows {
            let acc_row = &acc_i32[r * B_TILE..r * B_TILE + b_len];
            for (b_local, &val) in acc_row.iter().enumerate() {
                out[(b_start + b_local) * rows + r] = val;
            }
        }
    }

    Ok(())
}

/// Evaluates batched matrix multiplication `out[b * rows + r] = dot(W_ternary[r], X_f32[b])`
/// with **zero floating-point multiplications** using the T-MAC 4-trit LUT method.
pub fn tdot_lut4_batch_f32_into(
    weights: &Lut4WeightTable,
    inputs: &[f32],
    batch_size: usize,
    scratch: &mut Lut4Scratch,
    out: &mut [f32],
) -> Result<(), CoreError> {
    let cols = weights.planes_per_row * 64;
    let expected_inputs = batch_size.checked_mul(cols).unwrap_or(0);
    if inputs.len() != expected_inputs {
        return Err(CoreError::LengthMismatch {
            weights: expected_inputs,
            states: inputs.len(),
        });
    }
    if out.len() != batch_size * weights.rows {
        return Err(CoreError::LengthMismatch {
            weights: batch_size * weights.rows,
            states: out.len(),
        });
    }

    let rows = weights.rows;
    let groups_per_row = weights.groups_per_row();
    if rows == 0 || batch_size == 0 || cols == 0 {
        out.fill(0.0);
        return Ok(());
    }

    // Fast path for Batch = 1: dense [groups_per_row][81] f32 LUT avoids 64-lane stride overhead.
    if batch_size == 1 {
        let mut lut_scalar = vec![0.0f32; groups_per_row * LUT4_STATES];
        for g in 0..groups_per_row {
            let c_base = g * 4;
            let x0 = inputs[c_base];
            let x1 = inputs[c_base + 1];
            let x2 = inputs[c_base + 2];
            let x3 = inputs[c_base + 3];
            let dst = &mut lut_scalar[g * LUT4_STATES..(g + 1) * LUT4_STATES];
            build_lut4_scalar_f32(dst, x0, x1, x2, x3);
        }
        for r in 0..rows {
            let row_codes = &weights.codes[r * groups_per_row..(r + 1) * groups_per_row];
            let mut acc = 0.0f32;
            for (g, &code) in row_codes.iter().enumerate() {
                acc += lut_scalar[g * LUT4_STATES + (code as usize)];
            }
            out[r] = acc;
        }
        return Ok(());
    }

    scratch.ensure_rows(rows);
    let lut_tile = &mut scratch.lut_f32;
    let acc_tile = &mut scratch.acc_f32;

    const F32_G_TILE: usize = 8;
    for b_start in (0..batch_size).step_by(B_TILE) {
        let b_len = (batch_size - b_start).min(B_TILE);
        acc_tile[..rows * B_TILE].fill(0.0);

        for g_start in (0..groups_per_row).step_by(F32_G_TILE) {
            let g_len = (groups_per_row - g_start).min(F32_G_TILE);

            for g_local in 0..g_len {
                let c_base = (g_start + g_local) * 4;
                let mut x0 = [0.0f32; B_TILE];
                let mut x1 = [0.0f32; B_TILE];
                let mut x2 = [0.0f32; B_TILE];
                let mut x3 = [0.0f32; B_TILE];

                for b_local in 0..b_len {
                    let row_x = &inputs[(b_start + b_local) * cols + c_base..];
                    x0[b_local] = row_x[0];
                    x1[b_local] = row_x[1];
                    x2[b_local] = row_x[2];
                    x3[b_local] = row_x[3];
                }

                let lut_group =
                    &mut lut_tile[g_local * LUT4_STATES * B_TILE..(g_local + 1) * LUT4_STATES * B_TILE];
                build_lut4_group_f32(lut_group, b_len, &x0, &x1, &x2, &x3);
            }

            for r in 0..rows {
                let row_codes =
                    &weights.codes[r * groups_per_row + g_start..r * groups_per_row + g_start + g_len];
                let acc_row = &mut acc_tile[r * B_TILE..(r + 1) * B_TILE];

                for (g_local, &code) in row_codes.iter().enumerate() {
                    let lut_base = (g_local * LUT4_STATES + (code as usize)) * B_TILE;
                    let lut_vec = &lut_tile[lut_base..lut_base + B_TILE];
                    if b_len == B_TILE {
                        for k in 0..B_TILE {
                            acc_row[k] += lut_vec[k];
                        }
                    } else {
                        for k in 0..b_len {
                            acc_row[k] += lut_vec[k];
                        }
                    }
                }
            }
        }

        for r in 0..rows {
            let acc_row = &acc_tile[r * B_TILE..r * B_TILE + b_len];
            for (b_local, &val) in acc_row.iter().enumerate() {
                out[(b_start + b_local) * rows + r] = val;
            }
        }
    }

    Ok(())
}

#[inline]
fn decode_lane_i8(nz4: u8, sg4: u8, lane: u8) -> i8 {
    let bit = 1u8 << lane;
    if (nz4 & bit) == 0 {
        0
    } else if (sg4 & bit) == 0 {
        1
    } else {
        -1
    }
}

#[inline]
fn build_lut4_group_i8(
    lut_group: &mut [i8],
    b_len: usize,
    x0: &[i8; 64],
    x1: &[i8; 64],
    x2: &[i8; 64],
    x3: &[i8; 64],
) {
    let mut stage27 = [0i8; 27 * B_TILE];

    for d3 in 0..3usize {
        let m3 = (d3 as i8) - 1;
        for d2 in 0..3usize {
            let m2 = (d2 as i8) - 1;
            for d1 in 0..3usize {
                let m1 = (d1 as i8) - 1;
                let idx27 = d1 + 3 * d2 + 9 * d3;
                let dst = &mut stage27[idx27 * B_TILE..idx27 * B_TILE + b_len];
                for b in 0..b_len {
                    dst[b] = m1 * x1[b] + m2 * x2[b] + m3 * x3[b];
                }
            }
        }
    }

    for idx27 in 0..27usize {
        let base_slice = &stage27[idx27 * B_TILE..idx27 * B_TILE + b_len];
        let base_code = idx27 * 3;

        let dst0 = &mut lut_group[base_code * B_TILE..base_code * B_TILE + b_len];
        for b in 0..b_len {
            dst0[b] = base_slice[b] - x0[b];
        }
        let dst1 = &mut lut_group[(base_code + 1) * B_TILE..(base_code + 1) * B_TILE + b_len];
        dst1.copy_from_slice(base_slice);
        let dst2 = &mut lut_group[(base_code + 2) * B_TILE..(base_code + 2) * B_TILE + b_len];
        for b in 0..b_len {
            dst2[b] = base_slice[b] + x0[b];
        }
    }
}

#[inline]
fn build_lut4_group_f32(
    lut_group: &mut [f32],
    b_len: usize,
    x0: &[f32; 64],
    x1: &[f32; 64],
    x2: &[f32; 64],
    x3: &[f32; 64],
) {
    let mut stage27 = [0.0f32; 27 * B_TILE];

    for d3 in 0..3usize {
        let m3 = ((d3 as i32) - 1) as f32;
        for d2 in 0..3usize {
            let m2 = ((d2 as i32) - 1) as f32;
            for d1 in 0..3usize {
                let m1 = ((d1 as i32) - 1) as f32;
                let idx27 = d1 + 3 * d2 + 9 * d3;
                let dst = &mut stage27[idx27 * B_TILE..idx27 * B_TILE + b_len];
                for b in 0..b_len {
                    dst[b] = m1 * x1[b] + m2 * x2[b] + m3 * x3[b];
                }
            }
        }
    }

    for idx27 in 0..27usize {
        let base_slice = &stage27[idx27 * B_TILE..idx27 * B_TILE + b_len];
        let base_code = idx27 * 3;

        let dst0 = &mut lut_group[base_code * B_TILE..base_code * B_TILE + b_len];
        for b in 0..b_len {
            dst0[b] = base_slice[b] - x0[b];
        }
        let dst1 = &mut lut_group[(base_code + 1) * B_TILE..(base_code + 1) * B_TILE + b_len];
        dst1.copy_from_slice(base_slice);
        let dst2 = &mut lut_group[(base_code + 2) * B_TILE..(base_code + 2) * B_TILE + b_len];
        for b in 0..b_len {
            dst2[b] = base_slice[b] + x0[b];
        }
    }
}

#[inline]
fn build_lut4_scalar_f32(lut81: &mut [f32], x0: f32, x1: f32, x2: f32, x3: f32) {
    let mut stage27 = [0.0f32; 27];
    for d3 in 0..3usize {
        let s3 = ((d3 as i32) - 1) as f32 * x3;
        for d2 in 0..3usize {
            let s23 = ((d2 as i32) - 1) as f32 * x2 + s3;
            for d1 in 0..3usize {
                stage27[d1 + 3 * d2 + 9 * d3] = ((d1 as i32) - 1) as f32 * x1 + s23;
            }
        }
    }
    for idx27 in 0..27usize {
        let base = stage27[idx27];
        let c = idx27 * 3;
        lut81[c] = base - x0;
        lut81[c + 1] = base;
        lut81[c + 2] = base + x0;
    }
}
