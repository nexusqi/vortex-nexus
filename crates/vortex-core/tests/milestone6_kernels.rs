use vortex_core::{tdot_lut4_batch, tdot_zskip_slice, Lut4WeightTable, TritPlane64};

fn make_synth_planes(rows: usize, planes_per_row: usize, seed: u64, sparse_zeros: bool) -> Vec<TritPlane64> {
    let mut out = Vec::with_capacity(rows * planes_per_row);
    let mut state = seed | 1;
    for r in 0..rows {
        for p in 0..planes_per_row {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let nz = if sparse_zeros && (r + p) % 3 != 0 {
                0
            } else if sparse_zeros {
                state & 0x0F0F_0F0F_0F0F_0F0F
            } else {
                state
            };
            let sign = state.rotate_left(11) & nz;
            out.push(TritPlane64::checked_new(nz, sign).unwrap());
        }
    }
    out
}

fn eval_f32_reference(
    w_planes: &[TritPlane64],
    x_planes: &[TritPlane64],
    rows: usize,
    planes_per_row: usize,
    batch: usize,
) -> Vec<f32> {
    let cols = planes_per_row * 64;
    let mut w_f32 = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for p in 0..planes_per_row {
            let trits = w_planes[r * planes_per_row + p].to_trits();
            for k in 0..64 {
                w_f32[r * cols + p * 64 + k] = trits[k].unwrap() as f32;
            }
        }
    }
    let mut x_f32 = vec![0.0f32; batch * cols];
    for b in 0..batch {
        for p in 0..planes_per_row {
            let trits = x_planes[b * planes_per_row + p].to_trits();
            for k in 0..64 {
                x_f32[b * cols + p * 64 + k] = trits[k].unwrap() as f32;
            }
        }
    }

    let mut out = vec![0.0f32; batch * rows];
    for b in 0..batch {
        for r in 0..rows {
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += x_f32[b * cols + c] * w_f32[r * cols + c];
            }
            out[b * rows + r] = acc;
        }
    }
    out
}

#[test]
fn test_tdot_lut4_batch_exact_parity_d384_and_d1024() {
    for &dim in &[384usize, 1024usize] {
        let planes_per_row = dim / 64;
        let rows = dim;
        let w_planes = make_synth_planes(rows, planes_per_row, 0xCAFE_BABE_1234_5678, false);
        let lut_table = Lut4WeightTable::from_planes(&w_planes, rows, planes_per_row).unwrap();
        assert_eq!(lut_table.memory_bytes(), w_planes.len() * 16);

        for &batch in &[1usize, 4, 16, 64] {
            let x_planes = make_synth_planes(batch, planes_per_row, 0xDEAD_BEEF_9988_7766 + batch as u64, true);

            let lut_out = tdot_lut4_batch(&lut_table, &x_planes, batch).unwrap();
            assert_eq!(lut_out.len(), batch * rows);

            // Compare every element against tdot_zskip_slice
            for b in 0..batch {
                let xb = &x_planes[b * planes_per_row..(b + 1) * planes_per_row];
                for r in 0..rows {
                    let wr = &w_planes[r * planes_per_row..(r + 1) * planes_per_row];
                    let (zskip_val, _, trap) = tdot_zskip_slice(wr, xb).unwrap();
                    assert!(!trap);
                    assert_eq!(
                        lut_out[b * rows + r],
                        zskip_val,
                        "mismatch at dim={dim}, batch={batch}, b={b}, r={r}"
                    );
                }
            }

            if dim == 384 && batch <= 16 {
                let f32_ref = eval_f32_reference(&w_planes, &x_planes, rows, planes_per_row, batch);
                for (i, (&lut_i, &ref_f)) in lut_out.iter().zip(f32_ref.iter()).enumerate() {
                    assert!(
                        ((lut_i as f32) - ref_f).abs() < 1e-7,
                        "f32 parity drift at idx {i}: lut={lut_i}, ref={ref_f}"
                    );
                }
            }
        }
    }
}
