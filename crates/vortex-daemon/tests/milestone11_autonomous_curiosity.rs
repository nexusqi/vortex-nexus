use std::path::PathBuf;

use vortex_daemon::{execute_repl_command, VortexResonanceEngine};
use vortex_foundry::CorpusTrainerConfig;

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("vortex_m11_curiosity_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    let _ = std::fs::create_dir_all(&p);
    p
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn milestone11_autonomous_curiosity() {
    let sandbox = unique_dir("loop");
    let root = workspace_root();

    let (mut engine, _art) = VortexResonanceEngine::bootstrap_from_corpus(
        &root,
        &sandbox,
        CorpusTrainerConfig::default(),
    )
    .expect("corpus bootstrap");
    engine.set_workspace_root(&root);

    let snap = sandbox.join("curiosity.vortex");

    // 1. /forage-self ingests all vortex-* crate sources
    let self_msg = execute_repl_command(&mut engine, "/forage-self", &snap)
        .unwrap()
        .unwrap();
    eprintln!("\n[milestone11_autonomous_curiosity] {self_msg}");
    assert!(self_msg.contains("[FORAGE-SELF]"));
    assert!(engine.current_epoch_id() >= 1);

    // After self-ingestion the crystal should know core architectural modules by name.
    for probe in [
        "TritPlane64",
        "TenStageGate",
        "SparsityColumnPermuter",
        "DistilledContradictionHypergraph",
    ] {
        let reply = engine.respond_with_telemetry(probe, 12).unwrap();
        eprintln!(
            "  probe {probe:?} -> conf={:.2} epitaxial={} fused={} text={}",
            reply.epistemic_confidence,
            reply.matched_epitaxial_rule,
            reply.fused_epitaxial_context,
            reply.text.chars().take(120).collect::<String>()
        );
        assert!(
            reply.matched_epitaxial_rule
                || reply.fused_epitaxial_context
                || reply.epistemic_confidence >= 0.45,
            "expected {probe} to be known after /forage-self (conf={})",
            reply.epistemic_confidence
        );
        let known = reply.text.contains(probe)
            || reply.matched_epitaxial_rule
            || (reply.fused_epitaxial_context && reply.epistemic_confidence >= 0.75);
        assert!(
            known,
            "reply for {probe} should resolve architecturally, got: {}",
            reply.text
        );
    }

    // 2. External unpublished module should trigger AUTO-FORAGED curiosity loop
    let novel = sandbox.join("quantum_flux_capacitor.md");
    std::fs::write(
        &novel,
        r#"
# QuantumFluxCapacitor

QuantumFluxCapacitor — temporal ternary resonance buffer for Chronos flits.

pub struct QuantumFluxCapacitor {
    /// Holds unsettled ChronosShard tokens across epochs.
    pub capacity_trits: u32,
}

pub fn route_flux_capacitor(cap: &QuantumFluxCapacitor) -> u32 {
    cap.capacity_trits
}
"#,
    )
    .unwrap();

    // Point workspace_root at sandbox so curiosity can discover the novel file
    // while still being able to match the identifier in the markdown.
    // We also place a crates/ mirror entry so find_workspace_sources_for_query sees it.
    let fake_ws = sandbox.join("fake_ws");
    let crate_src = fake_ws.join("crates").join("vortex-flux").join("src");
    std::fs::create_dir_all(&crate_src).unwrap();
    std::fs::write(
        crate_src.join("lib.rs"),
        r#"
//! QuantumFluxCapacitor crate
pub struct QuantumFluxCapacitor {
    pub capacity_trits: u32,
}
pub fn route_flux_capacitor(cap: &QuantumFluxCapacitor) -> u32 {
    cap.capacity_trits
}
"#,
    )
    .unwrap();
    engine.set_workspace_root(&fake_ws);

    let before_epoch = engine.current_epoch_id();
    let conf_before = engine
        .compute_epistemic_confidence("Что делает QuantumFluxCapacitor?")
        .unwrap();
    eprintln!("  epistemic conf before curiosity: {conf_before:.3}");
    assert!(
        conf_before < 0.38,
        "novel module should be below epistemic threshold before forage, got {conf_before}"
    );

    let curious = engine
        .respond_with_telemetry("Что делает QuantumFluxCapacitor?", 16)
        .unwrap();
    eprintln!(
        "  AUTO reply: epoch {} -> {} | conf={:.2} | epitaxial={} fused={} from={:?}\n  text={}",
        before_epoch,
        curious.epoch_id,
        curious.epistemic_confidence,
        curious.matched_epitaxial_rule,
        curious.fused_epitaxial_context,
        curious.auto_foraged_from,
        curious.text.chars().take(220).collect::<String>()
    );

    assert!(
        curious.auto_foraged_from.is_some(),
        "expected autonomous forage hook to fire"
    );
    assert!(
        curious.text.contains("[AUTO-FORAGED from"),
        "reply must carry AUTO-FORAGED marker"
    );
    assert!(
        curious.epoch_id > before_epoch,
        "curiosity forage must advance epoch"
    );
    // Direct identifier probe after curiosity should resolve epitaxially.
    let direct = engine
        .respond_with_telemetry("QuantumFluxCapacitor", 8)
        .unwrap();
    eprintln!(
        "  direct probe: epitaxial={} text={}",
        direct.matched_epitaxial_rule,
        direct.text.chars().take(160).collect::<String>()
    );
    assert!(
        curious.text.contains("QuantumFluxCapacitor")
            || direct.text.contains("QuantumFluxCapacitor"),
        "auto-foraged knowledge must surface the module name"
    );
    assert!(
        curious.matched_epitaxial_rule
            || curious.fused_epitaxial_context
            || direct.matched_epitaxial_rule,
        "after auto-forage the crystal should answer from epitaxial knowledge"
    );

    let _ = std::fs::remove_dir_all(&sandbox);
}
