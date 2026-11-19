use std::path::PathBuf;

use vortex_daemon::{SynthesizeOptions, VortexResonanceEngine};
use vortex_foundry::CorpusTrainerConfig;

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "vortex_m13_adv_{tag}_{}",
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
fn milestone13_synthesize_adversarial_repair() {
    let sandbox = unique_dir("repair");
    let root = workspace_root();
    let (mut engine, _art) = VortexResonanceEngine::bootstrap_from_corpus(
        &root,
        &sandbox,
        CorpusTrainerConfig::default(),
    )
    .expect("corpus bootstrap");

    let dpo_before = engine.negative_dpo_count();
    let (_slot, skill, stages) = engine
        .synthesize_skill_with_options(
            "fn adversarial_popcnt_xor(a: u64, b: u64) -> u32",
            SynthesizeOptions {
                force_broken_first: true,
            },
        )
        .expect("adversarial synthesize must recover");

    eprintln!(
        "[milestone13_synthesize_adversarial_repair] skill={} stages={}/10 dpo {} -> {} source_hash={}",
        skill.name,
        stages,
        dpo_before,
        engine.negative_dpo_count(),
        &skill.source_hash[..16]
    );

    assert_eq!(stages, 10, "TenStageGate must pass 10/10 after repair");
    assert!(
        engine.negative_dpo_count() > dpo_before,
        "broken first draft must land in NegativeDpoLog"
    );
    assert!(
        skill.source.contains("count_ones"),
        "repaired source must be the popcnt oracle"
    );
    assert!(!skill.source.contains("not_a_u32"));
    assert!(
        engine.skill_registry().get("adversarial_popcnt_xor").is_some(),
        "skill must be registered in ActiveSkillRegistry"
    );

    let reply = engine
        .respond_with_telemetry("adversarial_popcnt_xor", 6)
        .expect("respond");
    assert!(
        reply.matched_epitaxial_rule || reply.text.contains("synthesized skill"),
        "repaired skill must be crystallized into EpitaxialHive: {}",
        reply.text
    );
}
