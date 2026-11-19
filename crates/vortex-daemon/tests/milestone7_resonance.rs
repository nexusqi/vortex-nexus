use std::path::PathBuf;

use vortex_core::EpochSlot;
use vortex_daemon::{ResonanceConfig, VortexResonanceEngine};

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("vortex_resonance_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

#[test]
fn milestone7_resonance_end_to_end_generation_and_footprint() {
    let sandbox = unique_dir("e2e");
    let cfg = ResonanceConfig {
        vocab_size: 256,
        d_model: 128,
        n_layers: 2,
        n_heads: 4,
        ffn_dim: 128,
        ste_steps: 2,
    };

    let engine = VortexResonanceEngine::bootstrap(cfg, None, &sandbox)
        .expect("bootstrap resonance engine");
    let fp = engine.footprint();

    assert_eq!(fp.epoch_id, 0);
    assert_eq!(fp.active_slot, EpochSlot::EpochA);
    assert!(fp.arena_used_bytes > 0);
    assert!(fp.total_active_ram_bytes < 16 * 1024 * 1024);

    // Batch = 1 token generation
    let (_seqs1, tps_b1, _z1) = engine.generate_tokens(&[vec![12, 45, 78]], 8).unwrap();
    assert!(tps_b1 > 0.0);

    // Batch = 16 token generation
    let prompts_b16: Vec<Vec<u16>> = (0..16).map(|i| vec![(i * 7 + 3) as u16, 42]).collect();
    let (seqs16, tps_b16, _z16) = engine.generate_tokens(&prompts_b16, 4).unwrap();
    assert_eq!(seqs16.len(), 16);
    assert!(seqs16.iter().all(|s| s.len() == 6));
    assert!(tps_b16 > 0.0);

    eprintln!(
        "[milestone7_resonance] Arena={:.1} KB | Fractal={:.1} KB | TotalRAM={:.1} KB | B=1: {:.1} tok/s | B=16: {:.1} tok/s",
        fp.arena_used_bytes as f64 / 1024.0,
        fp.fractal_compressed_bytes as f64 / 1024.0,
        fp.total_active_ram_bytes as f64 / 1024.0,
        tps_b1,
        tps_b16
    );

    let _ = std::fs::remove_dir_all(&sandbox);
}
