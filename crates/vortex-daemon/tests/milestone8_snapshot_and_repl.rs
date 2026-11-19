use std::path::PathBuf;

use vortex_core::{CoreIdentityVault, GenesisRoot};
use vortex_daemon::{
    execute_repl_command, run_scripted_repl_demo, DaemonError, ResonanceConfig,
    VortexResonanceEngine,
};

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("vortex_m8_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

#[test]
fn milestone8_persistent_snapshot_mmap_and_1bit_tamper_rejection() {
    let sandbox = unique_dir("snapshot");
    let snapshot_path = sandbox.join("genesis.vortex");

    let cfg = ResonanceConfig {
        vocab_size: 256,
        d_model: 128,
        n_layers: 2,
        n_heads: 4,
        ffn_dim: 128,
        ste_steps: 2,
    };

    let mut engine = VortexResonanceEngine::bootstrap(cfg, None, &sandbox).unwrap();
    let parent_genesis = engine.genesis_root().clone();

    // Mutate state through multiple epochs so LineageDag, EpitaxialAppend, TopologicalExcise,
    // SparsityColumnPermuter, and NegativeDpoLog are all non-trivial before saving!
    engine
        .teach_epitaxial_pair("alpha_rule", "preserved_across_mmap_reload")
        .unwrap();
    engine
        .teach_epitaxial_pair("beta_rule", "to_be_excised")
        .unwrap();
    engine.forget_epitaxial_pair("beta_rule").unwrap();

    let broken = "pub fn broken_snap() -> i32 { let x: &str = 1; x }";
    engine
        .evolve_with_sparsity_permuter(Some(broken))
        .unwrap();
    assert_eq!(engine.current_epoch_id(), 4);
    assert_eq!(engine.negative_dpo_count(), 1);

    let saved_bytes = engine.save_crystal_snapshot(&snapshot_path).unwrap();
    assert!(saved_bytes > 1024);

    // 1. Instant mmap load with authentic Parent GenesisRoot succeeds and preserves everything
    let mut reloaded = VortexResonanceEngine::load_crystal_snapshot(
        &snapshot_path,
        &parent_genesis,
        &sandbox,
    )
    .expect("authentic genesis.vortex loads cleanly via mmap");
    assert_eq!(reloaded.current_epoch_id(), 4);
    assert_eq!(reloaded.negative_dpo_count(), 1);
    assert_eq!(reloaded.genesis_root(), &parent_genesis);

    let alpha_reply = reloaded.respond_with_telemetry("alpha_rule", 16).unwrap();
    assert!(alpha_reply.matched_epitaxial_rule);
    assert_eq!(alpha_reply.text, "preserved_across_mmap_reload");

    // Forged Parent GenesisRoot must be rejected with LineageVerificationError
    let fake_vault = CoreIdentityVault::new(vec!["FAKE_PARENT".into()]);
    let wrong_genesis = GenesisRoot::mint(b"WRONG_GENESIS", &fake_vault, 1_760_000_000);
    let wrong_err =
        VortexResonanceEngine::load_crystal_snapshot(&snapshot_path, &wrong_genesis, &sandbox);
    assert!(
        matches!(wrong_err, Err(DaemonError::LineageVerificationError(_))),
        "wrong parent genesis must fail with LineageVerificationError"
    );

    // 2. Flip exactly 1 bit inside the EpochArena region of genesis.vortex -> must throw LineageVerificationError!
    let mut tampered = std::fs::read(&snapshot_path).unwrap();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0x01; // 1-bit flip!
    let tampered_path = sandbox.join("genesis_tampered_1bit.vortex");
    std::fs::write(&tampered_path, &tampered).unwrap();

    let tamper_err =
        VortexResonanceEngine::load_crystal_snapshot(&tampered_path, &parent_genesis, &sandbox);
    assert!(
        matches!(tamper_err, Err(DaemonError::LineageVerificationError(_))),
        "1-bit file tamper must throw LineageVerificationError"
    );

    let _ = std::fs::remove_dir_all(&sandbox);
}

#[test]
fn milestone8_repl() {
    let sandbox = unique_dir("repl");
    let snapshot_path = sandbox.join("genesis.vortex");

    let cfg = ResonanceConfig {
        vocab_size: 256,
        d_model: 128,
        n_layers: 2,
        n_heads: 4,
        ffn_dim: 128,
        ste_steps: 2,
    };

    let mut engine = VortexResonanceEngine::bootstrap(cfg, None, &sandbox).unwrap();
    let parent_genesis = engine.genesis_root().clone();

    // Run full scripted REPL command suite
    let transcript = run_scripted_repl_demo(&mut engine, &snapshot_path)
        .expect("scripted REPL command suite succeeds");
    assert_eq!(transcript.len(), 12);

    // Verify `/teach` preserved first rule while `/forget` excised the second rule
    let r1 = engine.respond_with_telemetry("who created vortex", 16).unwrap();
    assert!(r1.matched_epitaxial_rule);
    assert_eq!(
        r1.text,
        "NexusQI Parent Architecture (BLAKE3 anchored)"
    );

    let r2 = engine.respond_with_telemetry("hardware target", 16).unwrap();
    assert!(
        !r2.matched_epitaxial_rule,
        "forgotten trigger must no longer match epitaxial rule"
    );

    // Verify `/evolve` incremented NegativeDpoLog & activated SparsityColumnPermuter
    assert_eq!(engine.negative_dpo_count(), 1);
    // Epoch progression: 0 -> teach(1) -> teach(2) -> forget(3) -> evolve(4)
    assert_eq!(engine.current_epoch_id(), 4);

    // Verify `/save` created genesis.vortex and `/quit` exits cleanly
    assert!(snapshot_path.exists());
    assert!(execute_repl_command(&mut engine, "/quit", &snapshot_path)
        .unwrap()
        .is_none());

    let reloaded = VortexResonanceEngine::load_crystal_snapshot(
        &snapshot_path,
        &parent_genesis,
        &sandbox,
    )
    .unwrap();
    assert_eq!(reloaded.current_epoch_id(), 4);

    eprintln!("\n=== milestone8_repl transcript ===");
    for item in &transcript {
        eprintln!("{item}\n");
    }

    let _ = std::fs::remove_dir_all(&sandbox);
}
