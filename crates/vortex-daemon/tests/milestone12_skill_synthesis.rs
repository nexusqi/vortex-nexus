use std::path::PathBuf;

use vortex_daemon::{execute_repl_command, VortexResonanceEngine};
use vortex_foundry::CorpusTrainerConfig;

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "vortex_m12_synth_{tag}_{}",
        std::process::id()
    ));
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
fn milestone12_skill_synthesis() {
    let sandbox = unique_dir("skill");
    let root = workspace_root();
    let (mut engine, _art) = VortexResonanceEngine::bootstrap_from_corpus(
        &root,
        &sandbox,
        CorpusTrainerConfig::default(),
    )
    .expect("corpus bootstrap");
    engine.set_workspace_root(&root);

    let snap = sandbox.join("synth.vortex");
    let msg = execute_repl_command(
        &mut engine,
        "/synthesize fn fast_popcnt_xor(a: u64, b: u64) -> u32",
        &snap,
    )
    .expect("synthesize cmd")
    .expect("output");
    eprintln!("[milestone12_skill_synthesis] {msg}");
    assert!(msg.contains("[SYNTHESIZE]"));
    assert!(msg.contains("fast_popcnt_xor"));
    assert!(msg.contains("RustcMentor"));

    let reg = engine.skill_registry();
    assert_eq!(reg.len(), 1);
    let skill = reg.get("fast_popcnt_xor").expect("registered skill");
    assert!(skill.source.contains("count_ones"));
    assert!(skill.source.contains("forbid") || skill.signature.contains("fast_popcnt_xor"));

    let reply = engine
        .respond_with_telemetry("fast_popcnt_xor", 8)
        .expect("respond");
    assert!(
        reply.matched_epitaxial_rule || reply.text.contains("synthesized skill"),
        "skill should be crystallized into EpitaxialHive: {}",
        reply.text
    );
}
