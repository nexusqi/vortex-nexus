use std::hint::black_box;
use std::time::Instant;

use vortex_core::{
    tdot_lut4_batch_f32_into, tdot_lut4_batch_into, tdot_zskip_slice, Lut4Scratch,
    Lut4WeightTable, TritPlane64,
};

fn make_planes(rows: usize, planes_per_row: usize, seed: u64, zero_pct: u64) -> Vec<TritPlane64> {
    let mut out = Vec::with_capacity(rows * planes_per_row);
    let mut state = seed | 1;
    for r in 0..rows {
        for p in 0..planes_per_row {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let block_active = ((r as u64 * 31 + p as u64 * 17) % 100) >= zero_pct;
            let nz = if block_active { state } else { 0 };
            let sign = state.rotate_left(9) & nz;
            out.push(TritPlane64::new(nz, sign));
        }
    }
    out
}

fn unpack_to_f32(planes: &[TritPlane64], rows: usize, planes_per_row: usize) -> Vec<f32> {
    let cols = planes_per_row * 64;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for p in 0..planes_per_row {
            let trits = planes[r * planes_per_row + p].to_trits();
            for k in 0..64 {
                out[r * cols + p * 64 + k] = trits[k].unwrap_or(0) as f32;
            }
        }
    }
    out
}

#[inline(never)]
fn f32_matmul(w: &[f32], x: &[f32], rows: usize, cols: usize, batch: usize, out: &mut [f32]) {
    for b in 0..batch {
        let xb = &x[b * cols..(b + 1) * cols];
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += xb[c] * wr[c];
            }
            out[b * rows + r] = acc;
        }
    }
}

#[inline(never)]
fn zskip_matmul(
    w_planes: &[TritPlane64],
    x_planes: &[TritPlane64],
    rows: usize,
    planes_per_row: usize,
    batch: usize,
    out: &mut [i32],
) {
    for b in 0..batch {
        let xb = &x_planes[b * planes_per_row..(b + 1) * planes_per_row];
        for r in 0..rows {
            let wr = &w_planes[r * planes_per_row..(r + 1) * planes_per_row];
            let (dot, _, _) = tdot_zskip_slice(wr, xb).unwrap();
            out[b * rows + r] = dot;
        }
    }
}

fn bench_dim(dim: usize, zero_pct: u64) {
    let planes_per_row = dim / 64;
    let rows = dim;
    let w_planes = make_planes(rows, planes_per_row, 0x1234_5678_9ABC_DEF0, zero_pct);
    let w_f32 = unpack_to_f32(&w_planes, rows, planes_per_row);
    let lut_w = Lut4WeightTable::from_planes(&w_planes, rows, planes_per_row).unwrap();
    let mut scratch = Lut4Scratch::new(rows);

    println!(
        "\n=== Apple M3 Kernel Battle: d = {dim} ({rows}x{dim}, {zero_pct}% Block Zero-Skip) ==="
    );
    println!(
        "{:>6} | {:>10} | {:>10} | {:>10} | {:>12} | {:>24}",
        "Batch", "f32 (us)", "zskip (us)", "lut4 (us)", "lut4_f32(us)", "Fastest Ternary Kernel"
    );
    println!("-------+------------+------------+------------+--------------+--------------------------");

    for &batch in &[1usize, 4, 16, 64] {
        let x_planes = make_planes(batch, planes_per_row, 0xFEDC_BA98_7654_3210 + batch as u64, zero_pct);
        let x_f32 = unpack_to_f32(&x_planes, batch, planes_per_row);

        let iters = match (dim, batch) {
            (384, 1) => 400,
            (384, 4) => 200,
            (384, 16) => 80,
            (384, 64) => 40,
            (1024, 1) => 120,
            (1024, 4) => 60,
            (1024, 16) => 24,
            _ => 12,
        };

        let mut out_f32 = vec![0.0f32; batch * rows];
        let mut out_zskip = vec![0i32; batch * rows];
        let mut out_lut = vec![0i32; batch * rows];
        let mut out_lut_f32 = vec![0.0f32; batch * rows];

        // Warmup + parity check
        f32_matmul(&w_f32, &x_f32, rows, dim, batch, &mut out_f32);
        zskip_matmul(&w_planes, &x_planes, rows, planes_per_row, batch, &mut out_zskip);
        tdot_lut4_batch_into(&lut_w, &x_planes, batch, &mut scratch, &mut out_lut).unwrap();
        tdot_lut4_batch_f32_into(&lut_w, &x_f32, batch, &mut scratch, &mut out_lut_f32).unwrap();
        assert_eq!(out_zskip, out_lut);
        for (&a, &b) in out_f32.iter().zip(out_lut_f32.iter()) {
            assert!((a - b).abs() < 1e-4);
        }

        let t_f32 = Instant::now();
        for _ in 0..iters {
            f32_matmul(
                black_box(&w_f32),
                black_box(&x_f32),
                rows,
                dim,
                batch,
                black_box(&mut out_f32),
            );
        }
        let us_f32 = t_f32.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t_zskip = Instant::now();
        for _ in 0..iters {
            zskip_matmul(
                black_box(&w_planes),
                black_box(&x_planes),
                rows,
                planes_per_row,
                batch,
                black_box(&mut out_zskip),
            );
        }
        let us_zskip = t_zskip.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t_lut = Instant::now();
        for _ in 0..iters {
            tdot_lut4_batch_into(
                black_box(&lut_w),
                black_box(&x_planes),
                batch,
                &mut scratch,
                black_box(&mut out_lut),
            )
            .unwrap();
        }
        let us_lut = t_lut.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t_lut_f32 = Instant::now();
        for _ in 0..iters {
            tdot_lut4_batch_f32_into(
                black_box(&lut_w),
                black_box(&x_f32),
                batch,
                &mut scratch,
                black_box(&mut out_lut_f32),
            )
            .unwrap();
        }
        let us_lut_f32 = t_lut_f32.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let winner = if us_zskip <= us_lut {
            format!("tdot_zskip ({:.2}x vs lut4)", us_lut / us_zskip)
        } else {
            format!("tdot_lut4 ({:.2}x vs zskip)", us_zskip / us_lut)
        };

        println!(
            "{:>6} | {:>10.2} | {:>10.2} | {:>10.2} | {:>12.2} | {}",
            batch, us_f32, us_zskip, us_lut, us_lut_f32, winner
        );
    }
}

fn main() {
    bench_dim(384, 50);
    bench_dim(1024, 50);
    bench_dim(1024, 0);
}
