use std::collections::HashMap;
use std::time::Instant;

use safetensors::tensor::{Dtype, TensorView};
use vortex_core::TritPlane64;
use vortex_foundry::{
    excess_kurtosis, fwht_align_matrix_rows, fwht_align_padded, fwht_inplace,
    pack_trits_to_planes, FractalCrystal, ProgressiveSteCrystallizer, SafetensorsTeacher,
};

#[test]
fn test_fwht_orthonormality_involution_and_outlier_gaussianization() {
    // Power-of-two exact involution: FWHT(FWHT(x)) == x
    let mut vec_512: Vec<f32> = (0..512)
        .map(|i| ((i as f32 * 0.13).sin()) * 0.5)
        .collect();
    let orig = vec_512.clone();
    fwht_inplace(&mut vec_512).unwrap();
    fwht_inplace(&mut vec_512).unwrap();
    for (a, b) in orig.iter().zip(vec_512.iter()) {
        assert!((a - b).abs() < 1e-5, "involution drift: {a} vs {b}");
    }

    // d = 384 with heavy outlier spikes in 3 channels -> high kurtosis before FWHT, near-Gaussian after!
    let mut outlier_vec = vec![0.02f32; 384];
    for (i, v) in outlier_vec.iter_mut().enumerate() {
        *v *= if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    outlier_vec[7] = 45.0;
    outlier_vec[129] = -38.0;
    outlier_vec[311] = 41.0;

    let pre_kurt = excess_kurtosis(&outlier_vec);
    let aligned = fwht_align_padded(&outlier_vec).unwrap();
    assert_eq!(aligned.len(), 512);
    let post_kurt = excess_kurtosis(&aligned);

    assert!(pre_kurt > 50.0, "expected heavy outlier kurtosis, got {pre_kurt}");
    assert!(
        post_kurt.abs() < 2.5,
        "expected FWHT to flatten outliers toward Gaussian, got post_kurt={post_kurt}"
    );

    // L2 energy preservation (relative f32 tolerance)
    let pre_energy: f32 = outlier_vec.iter().map(|x| x * x).sum();
    let post_energy: f32 = aligned.iter().map(|x| x * x).sum();
    assert!(
        (pre_energy - post_energy).abs() / pre_energy < 1e-4,
        "energy drift: pre={pre_energy}, post={post_energy}"
    );
}

#[test]
fn test_safetensors_teacher_mmap_loader_f32_and_f16() {
    let f32_vals: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.25).collect();
    let mut f32_bytes = Vec::with_capacity(f32_vals.len() * 4);
    for v in &f32_vals {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }

    // IEEE-754 binary16 encoding for [1.0, -2.0, 0.5, 0.0]
    let f16_u16s: [u16; 4] = [0x3C00, 0xC000, 0x3800, 0x0000];
    let mut f16_bytes = Vec::with_capacity(8);
    for bits in f16_u16s {
        f16_bytes.extend_from_slice(&bits.to_le_bytes());
    }

    let mut tensors = HashMap::new();
    tensors.insert(
        "layer0.proj.weight".to_string(),
        TensorView::new(Dtype::F32, vec![4, 4], &f32_bytes).unwrap(),
    );
    tensors.insert(
        "layer0.scale".to_string(),
        TensorView::new(Dtype::F16, vec![4], &f16_bytes).unwrap(),
    );

    let serialized = safetensors::serialize(&tensors, &None).unwrap();
    let tmp_path = std::env::temp_dir().join(format!("vortex_teacher_{}.safetensors", std::process::id()));
    std::fs::write(&tmp_path, &serialized).unwrap();

    let teacher = SafetensorsTeacher::open(&tmp_path).unwrap();
    let mut names = teacher.tensor_names().unwrap();
    names.sort();
    assert_eq!(names, vec!["layer0.proj.weight", "layer0.scale"]);

    let (shape_w, loaded_w) = teacher.extract_f32("layer0.proj.weight").unwrap();
    assert_eq!(shape_w, vec![4, 4]);
    assert_eq!(loaded_w, f32_vals);

    let (shape_s, loaded_s) = teacher.extract_f32("layer0.scale").unwrap();
    assert_eq!(shape_s, vec![4]);
    assert_eq!(loaded_s, vec![1.0, -2.0, 0.5, 0.0]);

    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_d384_matrix_benchmark_distillation_and_fractal_dedup() {
    let rows = 384usize;
    let cols = 384usize;

    // Synthesize a 384x384 teacher weight matrix with structured self-similar blocks + outlier channels
    let mut teacher_matrix = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let motif = ((r % 16) as f32 * 0.37 + (c % 32) as f32 * 0.21).sin();
            let outlier = if c == 17 || c == 203 {
                if r % 2 == 0 { 6.0 } else { -6.0 }
            } else {
                0.0
            };
            teacher_matrix.push(motif + outlier);
        }
    }

    let t0 = Instant::now();
    let (aligned_teacher, padded_cols) =
        fwht_align_matrix_rows(&teacher_matrix, rows, cols).unwrap();
    let fwht_elapsed = t0.elapsed();
    assert_eq!(padded_cols, 512);

    // Initialize Progressive STE Crystallizer with slightly perturbed latent weights
    let init_latent: Vec<f32> = aligned_teacher
        .iter()
        .enumerate()
        .map(|(i, &w)| w * 0.85 + if i % 11 == 0 { 0.05 } else { -0.05 })
        .collect();

    let mut ste = ProgressiveSteCrystallizer::new(rows, padded_cols, init_latent).unwrap();
    let latent_ram = ste.latent_ram_bytes();
    assert_eq!(latent_ram, rows * padded_cols * 4); // 786,432 bytes (~768 KB)

    // Anneal alpha(t) from 0.0 -> 1.0 over 6 progressive steps
    let mut mse_history = Vec::new();
    for step in 0..=5 {
        let alpha = (step as f32) / 5.0;
        let mse = ste.step_ste(&aligned_teacher, 0.15, alpha).unwrap();
        mse_history.push(mse);
    }
    assert!(
        mse_history.last().unwrap().is_finite(),
        "MSE must stay finite during annealing"
    );

    // Crystallize and drop all f32 shadow weights from RAM
    let crystal = ste.crystallize_and_drop().unwrap();
    assert_eq!(crystal.rows, 384);
    assert_eq!(crystal.cols, 512);
    assert_eq!(crystal.planes_per_row, 8); // 512 / 64 = 8 planes per row

    let crystal_bytes = crystal.memory_bytes();
    assert_eq!(crystal_bytes, 384 * 8 * 16); // 49,152 bytes (48 KB vs 768 KB f32 = 16x reduction!)
    assert!(crystal_bytes * 16 <= latent_ram);

    // Evaluate a ternary inference dot product on row 0
    let probe = pack_trits_to_planes(&vec![1i8; 512]).unwrap();
    let (dot_sum, _skipped, trap) = crystal.eval_row(0, &probe).unwrap();
    assert!(!trap);
    assert!(dot_sum.abs() <= 512);

    // Compress crystallized blocks via FractalCrystal & test lossless reconstruction
    // Construct a structured crystal with repeating sparsity motifs across 384 rows (3,072 blocks)
    let mut motif_planes = Vec::with_capacity(384 * 8);
    for r in 0..384 {
        for p in 0..8 {
            let seed_nz = 0x5555_AAAA_0F0F_F0F0u64.rotate_left(((r % 4) * 8 + p) as u32);
            let sign = if r % 2 == 0 {
                seed_nz & 0x00FF_00FF_00FF_00FF
            } else {
                seed_nz & 0xFF00_FF00_FF00_FF00
            };
            motif_planes.push(TritPlane64::checked_new(seed_nz, sign).unwrap());
        }
    }

    let t1 = Instant::now();
    let fractal = FractalCrystal::compress(&motif_planes).unwrap();
    let fractal_elapsed = t1.elapsed();

    assert_eq!(fractal.refs.len(), 3072);
    assert!(
        fractal.deduplication_factor() >= 90.0,
        "expected strong fractal deduplication, got {}x",
        fractal.deduplication_factor()
    );
    assert!(fractal.compressed_bytes() < fractal.raw_ternary_bytes());

    let restored = fractal.decompress_all().unwrap();
    assert_eq!(restored, motif_planes);

    eprintln!(
        "[d=384 bench] fwht={:?}, fractal_compress={:?}, f32={}B -> crystal={}B -> fractal={}B ({}x dedup)",
        fwht_elapsed,
        fractal_elapsed,
        latent_ram,
        crystal_bytes,
        fractal.compressed_bytes(),
        fractal.deduplication_factor()
    );
}
