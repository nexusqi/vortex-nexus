use std::path::PathBuf;

use vortex_daemon::{ResonanceConfig, VortexResonanceEngine};

fn main() {
    let sandbox = PathBuf::from(format!(
        "{}/vortex_resonance_bench_{}",
        std::env::temp_dir().display(),
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&sandbox);

    let cfg = ResonanceConfig {
        vocab_size: 256,
        d_model: 256,
        n_layers: 4,
        n_heads: 4,
        ffn_dim: 256,
        ste_steps: 2,
    };

    let engine = VortexResonanceEngine::bootstrap(cfg, None, &sandbox).unwrap();
    let fp = engine.footprint();

    // Warmup
    let _ = engine.generate_tokens(&[vec![10, 20, 30]], 2).unwrap();

    // Measure Batch = 1 tokens/sec
    let (_seqs1, tps_b1, z1) = engine.generate_tokens(&[vec![10, 20, 30]], 16).unwrap();

    // Measure Batch = 16 tokens/sec
    let prompts_b16: Vec<Vec<u16>> = (0..16).map(|i| vec![(i * 11 + 5) as u16, 42, 99]).collect();
    let (_seqs16, tps_b16, z16) = engine.generate_tokens(&prompts_b16, 8).unwrap();

    println!("\n=== VortexResonanceEngine Apple M3 Benchmark (4L, d=256, vocab=256) ===");
    println!(
        "EpochArena: {:.1} KB ({:.2} MB) | FractalCrystal: {:.1} KB | Embeddings: {:.1} KB | Total Active RAM: {:.2} MB",
        fp.arena_used_bytes as f64 / 1024.0,
        fp.arena_used_bytes as f64 / (1024.0 * 1024.0),
        fp.fractal_compressed_bytes as f64 / 1024.0,
        fp.embedding_bytes as f64 / 1024.0,
        fp.total_active_ram_bytes as f64 / (1024.0 * 1024.0),
    );
    println!(
        "Batch =  1: {:>8.1} tokens/sec (zskip blocks: {})",
        tps_b1, z1
    );
    println!(
        "Batch = 16: {:>8.1} tokens/sec (zskip blocks: {})",
        tps_b16, z16
    );

    let _ = std::fs::remove_dir_all(&sandbox);
}
