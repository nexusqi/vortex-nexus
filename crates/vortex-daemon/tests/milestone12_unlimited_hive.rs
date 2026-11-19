use std::path::PathBuf;

use vortex_daemon::VortexResonanceEngine;
use vortex_foundry::CorpusTrainerConfig;

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "vortex_m12_hive_{tag}_{}",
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
fn milestone12_unlimited_hive() {
    let sandbox = unique_dir("banks");
    let root = workspace_root();
    let (mut engine, _art) = VortexResonanceEngine::bootstrap_from_corpus(
        &root,
        &sandbox,
        CorpusTrainerConfig::default(),
    )
    .expect("corpus bootstrap");
    engine.set_workspace_root(&root);

    let n_facts = 2_048usize;
    let mut facts = Vec::with_capacity(n_facts);
    for i in 0..n_facts {
        facts.push((
            format!("hive_fact_{i}"),
            format!("payload_for_fact_{i}_ok"),
        ));
    }

    // Single-epoch batch teach: hive auto-spawns child banks as prefixes fill.
    let (_slot, bits, written, spawned) = engine
        .teach_epitaxial_batch(&facts)
        .expect("teach_epitaxial_batch");
    assert!(bits > 0);
    assert_eq!(written, n_facts);
    assert!(
        spawned >= 1 || engine.hive_bank_count() > 1,
        "expected child bank spawn for >256 facts"
    );

    assert!(
        engine.hive_occupied_facts() >= n_facts,
        "expected >= {n_facts} hive facts, got {}",
        engine.hive_occupied_facts()
    );
    assert!(
        engine.hive_bank_count() > 1,
        "expected multi-bank hive, got {} bank(s)",
        engine.hive_bank_count()
    );
    eprintln!(
        "[milestone12_unlimited_hive] banks={} occupied={}",
        engine.hive_bank_count(),
        engine.hive_occupied_facts()
    );

    // Probe random facts: SimHash bank filter must keep pure hive lookup under 50 µs.
    let probes = [0usize, 7, 64, 255, 512, 1023, 1500, 2047];
    let mut worst_us = 0.0f64;
    for &i in &probes {
        let trig = format!("hive_fact_{i}");
        // Warm + timed lookups
        let _ = engine.hive_lookup_timed(&trig).expect("warm");
        let (resp, banks, us) = engine.hive_lookup_timed(&trig).expect("lookup");
        worst_us = worst_us.max(us);
        let resp = resp.expect("hive hit");
        assert!(
            resp.contains(&format!("payload_for_fact_{i}")),
            "unexpected hive payload for {trig}: {resp}"
        );
        assert!(banks >= 1);
        eprintln!("  hive_lookup {trig} -> {us:.1} µs (banks_probed={banks})");
    }
    assert!(
        worst_us < 50.0,
        "worst SimHash-filtered hive lookup {worst_us:.1} µs exceeds 50 µs budget"
    );

    // 0.0% forgetting: earliest facts survive after filling >256 slots.
    let (early, _, _) = engine.hive_lookup_timed("hive_fact_0").expect("early");
    assert!(early.unwrap().contains("payload_for_fact_0"));
}
