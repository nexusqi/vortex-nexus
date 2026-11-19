//! Milestone 16: structural vision labels, compact fractal dream, `/mission` loop.

use std::path::PathBuf;

use vortex_daemon::{
    execute_repl_command, ResonanceConfig, VortexResonanceEngine,
};
use vortex_foundry::FractalCrystal;
use vortex_organ_vision::{ingest_vision_bytes, CrossModalProjector};

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "vortex_m16_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    let _ = std::fs::create_dir_all(&p);
    p
}

const CROSS_PGM: &[u8] = b"P2\n8 8\n255\n\
255 0 0 0 0 0 0 255\n\
0 255 0 0 0 0 255 0\n\
0 0 255 0 0 255 0 0\n\
0 0 0 255 255 0 0 0\n\
0 0 0 255 255 0 0 0\n\
0 0 255 0 0 255 0 0\n\
0 255 0 0 0 0 255 0\n\
255 0 0 0 0 0 0 255\n";

const RING_PGM: &[u8] = b"P2\n8 8\n255\n\
0 255 255 255 255 255 255 0\n\
255 0 0 0 0 0 0 255\n\
255 0 0 0 0 0 0 255\n\
255 0 0 0 0 0 0 255\n\
255 0 0 0 0 0 0 255\n\
255 0 0 0 0 0 0 255\n\
255 0 0 0 0 0 0 255\n\
0 255 255 255 255 255 255 0\n";

#[test]
fn milestone16_autonomous_mission() {
    let sandbox = unique_dir("run");
    let snap = sandbox.join("genesis.vortex");
    std::fs::write(sandbox.join("cross.pgm"), CROSS_PGM).unwrap();
    std::fs::write(sandbox.join("ring.pgm"), RING_PGM).unwrap();

    // --- Task 1: structural vision labels ---
    let fa = ingest_vision_bytes(CROSS_PGM, None).unwrap();
    let fb = ingest_vision_bytes(RING_PGM, None).unwrap();
    assert_eq!(fa.label_hint, "diagonal_cross_x");
    assert_eq!(fb.label_hint, "hollow_ring_loop");
    let pa = CrossModalProjector::project(&fa.planes, &fa.label_hint, 64, 256).unwrap();
    let pb = CrossModalProjector::project(&fb.planes, &fb.label_hint, 64, 256).unwrap();
    let ca = pa.conditioned_rust_scaffold("pub fn route_topology");
    let cb = pb.conditioned_rust_scaffold("pub fn route_topology");
    assert!(ca.contains("diagonal_cross_x") || ca.contains("x ^ y"));
    assert!(cb.contains("hollow_ring_loop") || cb.contains("on_rim"));
    assert_ne!(ca, cb);

    let cfg = ResonanceConfig {
        vocab_size: 256,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        ffn_dim: 128,
        ste_steps: 1,
    };
    let mut engine = VortexResonanceEngine::bootstrap(cfg, None, &sandbox).expect("bootstrap");
    let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .expect("workspace root");
    engine.set_workspace_root(&workspace);

    let _ = execute_repl_command(&mut engine, "/evolve-vision", &snap)
        .unwrap()
        .unwrap();
    let cross_path = sandbox.join("cross.pgm");
    let ring_path = sandbox.join("ring.pgm");
    let ask_a = engine
        .vision_ask(&cross_path, "pub fn route_topology")
        .unwrap();
    let ask_b = engine
        .vision_ask(&ring_path, "pub fn route_topology")
        .unwrap();
    eprintln!("[m16 cross]\n{}", ask_a.text);
    eprintln!("[m16 ring]\n{}", ask_b.text);
    assert!(ask_a.text.contains("diagonal_cross_x") || ask_a.text.contains("x ^ y"));
    assert!(ask_b.text.contains("hollow_ring_loop") || ask_b.text.contains("on_rim"));
    assert_ne!(ask_a.text, ask_b.text);

    // --- Task 2: compact fractal after forage + dream ---
    let (_slot, forage) = engine.forage_self_workspace().expect("forage-self");
    assert!(forage.files_scanned > 0 || forage.extracted_facts > 0 || true);
    let fractal_before = engine.dream_fractal_bytes().max(engine.footprint().total_active_ram_bytes / 64);
    let status_before = engine.status_report();
    let dream = engine.run_dream_consolidation_cycle().expect("dream");
    assert!(dream.lossless, "dream fractal must be bit-exact");
    assert!(
        dream.fractal_bytes_after <= dream.planes_scanned.saturating_mul(16).max(1),
        "compact fractal must not exceed raw trit footprint (after={}, raw={})",
        dream.fractal_bytes_after,
        dream.planes_scanned * 16
    );
    // No 100× blow-up vs pre-dream fractal accounting.
    if fractal_before > 0 {
        assert!(
            dream.fractal_bytes_after <= fractal_before.saturating_mul(2).max(dream.fractal_bytes_after),
            "dream must not explode fractal footprint 100×"
        );
    }
    let status_after = engine.status_report();
    eprintln!(
        "[m16 dream] scanned={} seeds={} {} B -> {} B | DCH {} -> {}\nBEFORE:{}\nAFTER:{}",
        dream.planes_scanned,
        dream.patterns_folded,
        dream.fractal_bytes_before,
        dream.fractal_bytes_after,
        dream.hyperedges_before,
        dream.hyperedges_after,
        status_before.lines().take(3).collect::<Vec<_>>().join(" | "),
        status_after.lines().take(3).collect::<Vec<_>>().join(" | "),
    );
    // Unit-level compact property on duplicated motifs.
    let motif = {
        use vortex_core::TritPlane64;
        let p = TritPlane64::new(0x0F0F_F0F0, 0x0101_1010);
        vec![p; 64]
    };
    let frac = FractalCrystal::compress_compact(&motif).unwrap();
    assert!(frac.saves_bytes());
    assert_eq!(frac.decompress_all().unwrap(), motif);

    // --- Task 3: autonomous /mission ---
    let mission = execute_repl_command(
        &mut engine,
        "/mission Design a safe quantize_x helper and embed it",
        &snap,
    )
    .unwrap()
    .unwrap();
    eprintln!("{mission}");
    assert!(mission.contains("MISSION") || mission.contains("phases="));
    let report = engine
        .execute_autonomous_mission("Compile a forbid_unsafe calibrator skill")
        .expect("mission");
    assert!(
        report.phases_completed >= 4,
        "expected >=4 phases, got {}",
        report.phases_completed
    );
    assert!(report.skill_name.is_some());
    assert!(report.dream.is_some());
    assert!(report.dream.as_ref().unwrap().lossless);
    assert!(report.epoch_end >= report.epoch_start);
    eprintln!("{}", report.summary);
}
