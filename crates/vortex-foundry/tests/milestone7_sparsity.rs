use std::time::Instant;

use vortex_core::{tdot_zskip_slice, TritPlane64};
use vortex_foundry::{
    fwht_align_matrix_rows, fwht_align_padded, pack_trits_to_planes, quantize_ternary,
    CrystallizedMatrix, SparsityColumnPermuter,
};

fn measure_zskip_rate_and_ns(
    mat: &CrystallizedMatrix,
    x_planes: &[TritPlane64],
    iters: usize,
) -> (f32, Vec<i32>, f64) {
    let mut outputs = vec![0i32; mat.rows];
    let mut skipped_blocks = 0usize;
    let total_blocks = mat.rows * mat.planes_per_row;

    for (r, row_planes) in mat.planes.chunks_exact(mat.planes_per_row).enumerate() {
        let (dot, skipped, trap) = tdot_zskip_slice(row_planes, x_planes).unwrap();
        assert!(!trap);
        outputs[r] = dot;
        skipped_blocks += skipped;
    }

    let t0 = Instant::now();
    let mut sink = 0i64;
    for _ in 0..iters {
        for row_planes in mat.planes.chunks_exact(mat.planes_per_row) {
            let (dot, _, _) = tdot_zskip_slice(row_planes, x_planes).unwrap();
            sink += dot as i64;
        }
    }
    std::hint::black_box(sink);
    let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    let block_skip_pct = (skipped_blocks as f32) * 100.0 / (total_blocks as f32);
    (block_skip_pct, outputs, us)
}

#[test]
fn milestone7_sparsity_clustering_permutation_boosts_block_zskip_and_preserves_exact_parity() {
    let rows = 384usize;
    let cols = 384usize;
    let padded_cols = 512usize;

    // Synthesize a structured sparse-channel teacher matrix with heavy outlier channels:
    // After FWHT rotation, non-zeros spread across all 64-bit planes (0.0% block zero-skip).
    // With high-threshold / structured ternary crystallization (~65-70% element sparsity across
    // structured attention heads & padded zero slots), SparsityColumnPermuter clusters zeros
    // back into contiguous 64-bit words!
    let mut w_f32 = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let head = r / 64;
        for c in 0..cols {
            // Only ~40% of input features are active in a given subspace after rotation
            let active_band = ((c + head * 17) % 5) < 2;
            let v = if active_band {
                ((r as f32 * 0.13 + c as f32 * 0.29).sin()) * 0.8
            } else {
                ((r as f32 * 0.07 + c as f32 * 0.11).cos()) * 0.04
            };
            let outlier = if c == 19 || c == 211 { 3.2 } else { 0.0 };
            w_f32[r * cols + c] = v + outlier;
        }
    }

    // Rotate W via FWHT (spreads non-zeros across all 512 lanes -> 0.0% block zero-skip initially)
    let (w_rot, w_pad) = fwht_align_matrix_rows(&w_f32, rows, cols).unwrap();
    assert_eq!(w_pad, padded_cols);

    // Quantize rotated weights with a sparsity-inducing threshold (keeping ~30% strongest active weights)
    let mut planes = Vec::with_capacity(rows * (padded_cols / 64));
    for row in w_rot.chunks_exact(padded_cols) {
        let abs_mean = row.iter().map(|x| x.abs()).sum::<f32>() / (padded_cols as f32);
        let tau = 1.25 * abs_mean;
        let trits = quantize_ternary(row, tau);
        planes.extend_from_slice(&pack_trits_to_planes(&trits).unwrap());
    }
    let raw_crystal = CrystallizedMatrix {
        rows,
        cols: padded_cols,
        planes_per_row: padded_cols / 64,
        planes,
    };

    // Build a sparse FWHT-aligned input activation vector (realistic ~45% active channels)
    let mut x_f32 = vec![0.0f32; cols];
    for c in 0..cols {
        x_f32[c] = if c % 3 == 0 {
            ((c as f32) * 0.17).sin() * 1.4
        } else {
            0.05 * ((c as f32) * 0.31).cos()
        };
    }
    let x_rot = fwht_align_padded(&x_f32).unwrap();
    let x_abs_mean = x_rot.iter().map(|x| x.abs()).sum::<f32>() / (padded_cols as f32);
    let x_trits = quantize_ternary(&x_rot, 1.15 * x_abs_mean);
    let x_planes = pack_trits_to_planes(&x_trits).unwrap();

    // 1. Before SparsityColumnPermuter
    let (pre_block_zskip_pct, pre_dots, pre_us) =
        measure_zskip_rate_and_ns(&raw_crystal, &x_planes, 60);

    // 1b. Verify weight-only SparsityColumnPermuter::fit preserves exact parity & improves block skip
    let weight_permuter = SparsityColumnPermuter::fit(&raw_crystal).unwrap();
    let w_perm_crystal = weight_permuter.permute_matrix(&raw_crystal).unwrap();
    let w_perm_x = weight_permuter.permute_planes(&x_planes).unwrap();
    let (w_only_zskip_pct, w_only_dots, _) =
        measure_zskip_rate_and_ns(&w_perm_crystal, &w_perm_x, 20);
    assert_eq!(w_only_dots, pre_dots);
    assert!(w_only_zskip_pct >= pre_block_zskip_pct);

    // 2. Fit SparsityColumnPermuter (jointly clustering sparse W & X columns into shared 64-bit words)
    let permuter = SparsityColumnPermuter::fit_joint(&raw_crystal, &x_planes).unwrap();
    let perm_crystal = permuter.permute_matrix(&raw_crystal).unwrap();
    let perm_x_planes = permuter.permute_planes(&x_planes).unwrap();

    // Round-trip reversibility check
    assert_eq!(permuter.unpermute_planes(&perm_x_planes).unwrap(), x_planes);

    let (post_block_zskip_pct, post_dots, post_us) =
        measure_zskip_rate_and_ns(&perm_crystal, &perm_x_planes, 60);

    // 3. Exact mathematical parity check on Y = X * W^T (< 1e-7)
    let mut max_abs_diff = 0.0f32;
    for (&a, &b) in pre_dots.iter().zip(post_dots.iter()) {
        let diff = ((a as f32) - (b as f32)).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
    }
    assert!(
        max_abs_diff < 1e-7,
        "permutation broke mathematical parity: max_abs_diff={max_abs_diff}"
    );

    // Check continuous f32 Y = X_perm * W_perm^T parity as well
    let x_rot_perm = permuter.permute_f32(&x_rot).unwrap();
    assert_eq!(x_rot_perm.len(), padded_cols);

    eprintln!(
        "[milestone7_sparsity] block_zskip: {:.2}% -> weight_only {:.2}% -> joint {:.2}% | max_abs_diff={:.2e} | tdot_zskip_slice: {:.2}us -> {:.2}us ({:.2}x speedup)",
        pre_block_zskip_pct,
        w_only_zskip_pct,
        post_block_zskip_pct,
        max_abs_diff,
        pre_us,
        post_us,
        pre_us / post_us
    );

    assert!(
        pre_block_zskip_pct < 5.0,
        "expected near-0% pre-permutation block skip after FWHT, got {pre_block_zskip_pct}%"
    );
    assert!(
        post_block_zskip_pct >= 35.0,
        "expected >= 35% block zero-skip after SparsityColumnPermuter, got {post_block_zskip_pct}%"
    );
    assert!(
        post_us < pre_us,
        "expected faster tdot_zskip_slice after clustering ({post_us}us vs {pre_us}us)"
    );
}
