use std::path::PathBuf;

use vortex_core::{has_repeated_ngram, EpochSlot};
use vortex_daemon::{execute_repl_command, VortexResonanceEngine};
use vortex_foundry::CorpusTrainerConfig;

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("vortex_m10_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

#[test]
fn milestone10_generalization() {
    let sandbox = unique_dir("gen");
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    let (mut engine, artifact) = VortexResonanceEngine::bootstrap_from_corpus(
        &workspace_root,
        &sandbox,
        CorpusTrainerConfig::default(),
    )
    .expect("bootstrap subword + Hamming resonance engine");

    eprintln!(
        "\n[milestone10_generalization] tokens: train={}, val={} | Train PPL: {:.2} -> {:.2} | Val PPL: {:.2} -> {:.2} | Hamming nodes: {}",
        artifact.train_tokens_len,
        artifact.val_tokens_len,
        artifact.initial_perplexity,
        artifact.crystallized_perplexity,
        artifact.epoch_metrics[0].val_perplexity,
        artifact.crystallized_val_perplexity,
        artifact.semantic_nodes.len()
    );

    // Both Train PPL and Holdout Validation PPL improve cleanly!
    assert!(artifact.crystallized_perplexity < artifact.initial_perplexity * 0.25);
    assert!(artifact.crystallized_val_perplexity < artifact.epoch_metrics[0].val_perplexity * 0.5);

    // Unseen / paraphrased queries must produce coherent relevant continuations via Ternary Hamming Attention
    for query in [
        "Как работает пропуск нулей в TritPlane64?",
        "fn custom_kernel_test(",
    ] {
        let reply = engine.respond_with_telemetry(query, 20).unwrap();
        assert!(!reply.matched_epitaxial_rule);
        assert!(
            !has_repeated_ngram(&reply.generated_token_ids, 3),
            "repeated trigram on unseen query '{query}'"
        );
        assert!(
            !reply.text.contains('\u{FFFD}'),
            "invalid UTF-8 replacement char in output for '{query}': {}",
            reply.text
        );
        assert!(!reply.text.trim().is_empty());
        eprintln!(
            "  unseen query: {:?}\n  output      : {:?}\n  [Epoch {} | RAM {:.1} KB | {:.1} tok/s]",
            query, reply.text, reply.epoch_id, reply.active_ram_kb, reply.tokens_per_sec
        );
    }

    let _ = std::fs::remove_dir_all(&sandbox);
}

#[test]
fn milestone10_epistemic_forager() {
    let sandbox = unique_dir("forage");
    std::fs::create_dir_all(&sandbox).unwrap();
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    let (mut engine, _art) = VortexResonanceEngine::bootstrap_from_corpus(
        &workspace_root,
        &sandbox,
        CorpusTrainerConfig::default(),
    )
    .expect("bootstrap engine");

    let snap_path = sandbox.join("forage_genesis.vortex");

    // Seed an existing parent rule to prove 0.0% forgetting across /forage
    engine
        .teach_epitaxial_pair("Кто твой создатель?", "Александр (Genesis Root Anchor)")
        .unwrap();

    // Point curiosity at an empty workspace so AUTO-FORAGE cannot ingest ChronosShard early
    // (real crates/tests also contain the token as a string literal).
    let empty_ws = sandbox.join("empty_ws");
    std::fs::create_dir_all(empty_ws.join("crates")).unwrap();
    engine.set_workspace_root(&empty_ws);

    // Before the novel doc exists: engine has zero knowledge of ChronosShard
    let before = engine.respond_with_telemetry("ChronosShard", 12).unwrap();
    assert!(!before.matched_epitaxial_rule);
    assert!(!before.fused_epitaxial_context);
    assert!(!before.text.contains("квантово-устойчивый"));
    assert!(before.auto_foraged_from.is_none());

    // Create an external novel specification file about a fictitious module `ChronosShard`
    let doc_path = sandbox.join("chronos_shard.md");
    std::fs::write(
        &doc_path,
        r#"# ChronosShard
ChronosShard — это квантово-устойчивый тернарный маршрутизатор эпох в сети NexusQI.

```rust
/// Маршрутизирует пакеты между изолированными аренами
pub struct ChronosShard {
    pub epoch_window: u32,
}

pub fn route_chronos_flit(epoch: u16, lane_mask: u64) -> u64 {
    lane_mask.rotate_left(epoch as u32)
}
```
"#,
    )
    .unwrap();

    // Run `/forage <path>` via REPL command
    let epoch_before = engine.current_epoch_id();
    let forage_out = execute_repl_command(
        &mut engine,
        &format!("/forage {}", doc_path.display()),
        &snap_path,
    )
    .unwrap()
    .unwrap();
    eprintln!("\n[milestone10_forage] {forage_out}");
    assert!(forage_out.contains("[FORAGE]"));
    assert_eq!(engine.current_epoch_id(), epoch_before + 1);

    // Mode 1: Exact EPITAXIAL lookup on extracted heading / Rust symbol
    let exact_doc = engine.respond_with_telemetry("ChronosShard", 12).unwrap();
    assert!(exact_doc.matched_epitaxial_rule);
    assert!(exact_doc.text.contains("квантово-устойчивый"));

    let exact_fn = engine
        .respond_with_telemetry("route_chronos_flit", 12)
        .unwrap();
    assert!(exact_fn.matched_epitaxial_rule);
    assert!(exact_fn.text.contains("route_chronos_flit"));

    // Mode 2: Paraphrased question still resolves via identifier probe / fusion
    // (Milestone 11: CamelCase tokens in the prompt hit the epitaxial key directly).
    let fused = engine
        .respond_with_telemetry("Объясни зачем нужен ChronosShard в системе", 12)
        .unwrap();
    assert!(
        fused.matched_epitaxial_rule || fused.fused_epitaxial_context,
        "paraphrase must resolve ChronosShard knowledge"
    );
    assert!(fused.text.contains("квантово-устойчивый"));

    // Prior /teach fact survived with 0.0% forgetting!
    let legacy = engine
        .respond_with_telemetry("Кто твой создатель?", 12)
        .unwrap();
    assert!(legacy.matched_epitaxial_rule);
    assert_eq!(legacy.text, "Александр (Genesis Root Anchor)");
    assert_eq!(engine.current_epoch_id(), 2);
    assert_eq!(
        engine.footprint().active_slot,
        EpochSlot::EpochA
    );

    let _ = std::fs::remove_dir_all(&sandbox);
}
