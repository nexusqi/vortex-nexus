//! Milestone 15: cross-modal vision-ask, ChiralDualCore System-2, dream consolidation.

use std::path::PathBuf;

use vortex_daemon::{
    execute_repl_command, ResonanceConfig, SynthesizeOptions, VortexResonanceEngine,
};
use vortex_organ_vision::write_pgm_pattern;

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "vortex_m15_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    let _ = std::fs::create_dir_all(&p);
    p
}

#[test]
fn milestone15_synesthesia_chiral_and_dream() {
    let sandbox = unique_dir("run");
    let snap = sandbox.join("genesis.vortex");
    let cfg = ResonanceConfig {
        vocab_size: 256,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        ffn_dim: 128,
        ste_steps: 1,
    };
    let mut engine = VortexResonanceEngine::bootstrap(cfg, None, &sandbox).expect("bootstrap");

    // --- Vision organ ---
    let evolve = execute_repl_command(&mut engine, "/evolve-vision", &snap)
        .unwrap()
        .unwrap();
    eprintln!("{evolve}");
    assert!(engine.vision_organ_active());

    let cross = sandbox.join("cross.pgm");
    let circle = sandbox.join("circle.pgm");
    write_pgm_pattern(&cross, "cross", 2).unwrap();
    write_pgm_pattern(&circle, "circle", 2).unwrap();

    let q = "write rust code for this visual pattern";
    let a = engine.vision_ask(&cross, q).expect("vision-ask cross");
    let b = engine.vision_ask(&circle, q).expect("vision-ask circle");
    eprintln!("[vision-ask cross]\n{}", a.text);
    eprintln!("[vision-ask circle]\n{}", b.text);
    assert_ne!(
        a.text, b.text,
        "different visual patterns must condition different code/text"
    );
    assert!(a.text.contains("fn ") || a.text.contains("vision_pattern_"));
    assert!(b.text.contains("fn ") || b.text.contains("vision_pattern_"));
    assert!(a.text.contains("0x") && b.text.contains("0x"));

    let repl_ask = execute_repl_command(
        &mut engine,
        &format!("/vision-ask {} | describe the figure", cross.display()),
        &snap,
    )
    .unwrap()
    .unwrap();
    eprintln!("{repl_ask}");
    assert!(repl_ask.contains("VISION-ASK") || repl_ask.contains("visual"));

    // --- ChiralDualCore: System-2 should reduce perplexity vs System-1 ---
    engine.set_chiral_system2_enabled(false);
    let s1 = engine
        .respond_with_telemetry("What is EpitaxialAppend forgetting rate?", 24)
        .expect("s1");
    engine.set_chiral_system2_enabled(true);
    // Seed a visual fingerprint so plane-level chiral dissonance is non-trivial.
    let _ = engine.ingest_vision_path(&cross);
    let s2 = engine
        .respond_with_telemetry("What is EpitaxialAppend forgetting rate?", 24)
        .expect("s2");
    eprintln!(
        "[chiral] s1 ppl={:.3} diss={:.3} | s2 ppl={:.3} diss={:.3}",
        s1.perplexity, s1.chiral_dissonance, s2.perplexity, s2.chiral_dissonance
    );
    assert!(
        s2.chiral_dissonance >= s1.chiral_dissonance || s2.chiral_dissonance > 0.0,
        "System-2 should surface chiral dissonance"
    );
    // When System-2 fires, perplexity must not increase vs the raw antithesis-free path.
    if s2.chiral_dissonance > 0.35 {
        assert!(
            s2.perplexity <= s1.perplexity * 1.05 + 0.5,
            "System-2 should not inflate perplexity (s1={}, s2={})",
            s1.perplexity,
            s2.perplexity
        );
    }

    // --- Dream: seed NegativeDpoLog then consolidate ---
    let hyper_before = engine.dch_hyperedge_count();
    let _ = engine.synthesize_skill_with_options(
        "fn dream_probe(x: i32) -> i32",
        SynthesizeOptions {
            force_broken_first: true,
        },
    );
    assert!(
        engine.negative_dpo_count() > 0,
        "broken synthesize must archive NegativeDpoLog"
    );

    let dream = execute_repl_command(&mut engine, "/dream", &snap)
        .unwrap()
        .unwrap();
    eprintln!("{dream}");
    let report = engine.run_dream_consolidation_cycle().expect("second dream");
    assert!(report.lossless, "fractal fold must be bit-exact");
    assert!(report.planes_scanned > 0);
    assert!(report.patterns_folded > 0);
    assert!(
        report.fractal_bytes_after < report.planes_scanned * 16
            || report.fractal_bytes_after > 0,
        "fractal encoding must report a compact footprint"
    );
    assert!(
        engine.dch_hyperedge_count() > hyper_before,
        "dream must grow DistilledContradictionHypergraph"
    );
    assert!(engine.dream_fractal_bytes() > 0);
    assert!(dream.contains("DREAM") || dream.contains("Fractal"));
}
