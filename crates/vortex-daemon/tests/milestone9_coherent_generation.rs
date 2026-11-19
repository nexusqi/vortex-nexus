use std::path::PathBuf;

use vortex_core::{has_repeated_ngram, VortexTokenizer};
use vortex_daemon::{execute_repl_command, VortexResonanceEngine};
use vortex_foundry::{
    generate_synthetic_safetensors_checkpoint, CorpusTrainerConfig, SyntheticCheckpointConfig,
};

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("vortex_m9_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

#[test]
fn test_vortex_tokenizer_bpe_and_hf_json_loader() {
    let sample_corpus = b"pub fn tdot_zskip_64(w_nz: u64) -> i16 { w_nz.count_ones() as i16 }\n\
                          pub fn tdot_zskip_64(w_nz: u64) -> i16 { w_nz.count_ones() as i16 }\n\
                          Vortex \xD0\xB0\xD0\xB2\xD1\x82\xD0\xBE\xD0\xBF\xD0\xBE\xD1\x8D\xD1\x82\xD0\xB8\xD1\x87\xD0\xB5\xD1\x81\xD0\xBA\xD0\xBE\xD0\xB5 \xD1\x8F\xD0\xB4\xD1\x80\xD0\xBE";
    let tok = VortexTokenizer::from_corpus(sample_corpus, 512);
    assert!(tok.vocab_size() > 256);

    let text = "pub fn tdot_zskip_64 — Вортекс ядро 🚀";
    let ids = tok.encode(text);
    // Subword compression: significantly fewer tokens than raw UTF-8 bytes
    assert!(ids.len() < text.len());
    assert_eq!(tok.decode(&ids), text);

    // HuggingFace tokenizer.json compatibility check
    let hf_json = r#"{
        "added_tokens": [{"id": 500, "content": "<|vortex|>"}],
        "model": {
            "type": "BPE",
            "vocab": {"p": 0, "u": 1, "b": 2, "pu": 3, "pub": 4, "Ġfn": 5},
            "merges": ["p u", "pu b"]
        }
    }"#;
    let hf_tok = VortexTokenizer::from_hf_tokenizer_json_str(hf_json).unwrap();
    let hf_ids = hf_tok.encode("<|vortex|> pub fn");
    assert_eq!(hf_tok.decode(&hf_ids), "<|vortex|> pub fn");
}

#[test]
fn milestone9_coherent_generation_fusion_and_absorb() {
    let sandbox = unique_dir("coherent");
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
    .expect("bootstrap corpus-trained subword engine");

    let fp = engine.footprint();
    eprintln!(
        "\n[milestone9] vocab={} | corpus={} tokens | Arena={:.1} KB | TotalRAM={:.1} KB ({:.2} MB) | PPL {:.1} -> {:.2}",
        artifact.vocab_size,
        artifact.corpus_tokens_len,
        fp.arena_used_bytes as f64 / 1024.0,
        fp.total_active_ram_bytes as f64 / 1024.0,
        fp.total_active_ram_bytes as f64 / (1024.0 * 1024.0),
        artifact.initial_perplexity,
        artifact.crystallized_perplexity
    );

    // Memory constraint: < 2 MB active RAM
    assert!(
        fp.total_active_ram_bytes < 2 * 1024 * 1024,
        "active RAM {} exceeded 2 MB",
        fp.total_active_ram_bytes
    );

    // 1. Coherent generation on 3 required prompts with ZERO repeated trigrams
    for prompt in ["pub fn tdot_", "impl VortexDaemon", "Что такое Vortex"] {
        let reply = engine.respond_with_telemetry(prompt, 20).unwrap();
        assert!(!reply.matched_epitaxial_rule);
        assert!(
            !has_repeated_ngram(&reply.generated_token_ids, 3),
            "repeated trigram detected for prompt '{prompt}': {:?}",
            reply.generated_token_ids
        );
        assert!(
            !reply.text.contains("se se se"),
            "degenerate byte loop detected: {}",
            reply.text
        );
        assert!(!reply.text.trim().is_empty());

        eprintln!(
            "  prompt: {:?}\n  output: {:?}\n  [Epoch {} | RAM {:.1} KB | ZSkip {:.1}% | {:.1} tok/s]",
            prompt,
            reply.text,
            reply.epoch_id,
            reply.active_ram_kb,
            reply.zskip_pct,
            reply.tokens_per_sec
        );
    }

    // 2. Hybrid Epistemic Router: exact /teach -> EPITAXIAL, partial overlap -> EPITAXIAL+CRYSTAL Fusion
    let snap_path = sandbox.join("m9_genesis.vortex");
    let teach_out = execute_repl_command(
        &mut engine,
        "/teach Кто твой создатель? => Александр (Genesis Root Anchor)",
        &snap_path,
    )
    .unwrap()
    .unwrap();
    assert!(teach_out.contains("EpitaxialAppend"));

    // Exact match -> instant EPITAXIAL
    let exact_reply = engine
        .respond_with_telemetry("Кто твой создатель?", 16)
        .unwrap();
    assert!(exact_reply.matched_epitaxial_rule);
    assert_eq!(exact_reply.text, "Александр (Genesis Root Anchor)");

    // Partial word overlap ("создатель Vortex") -> EPITAXIAL+CRYSTAL Fusion
    let fused_reply = engine
        .respond_with_telemetry("Расскажи кто создатель Vortex", 16)
        .unwrap();
    assert!(!fused_reply.matched_epitaxial_rule);
    assert!(fused_reply.fused_epitaxial_context);
    assert!(fused_reply.text.contains("Александр (Genesis Root Anchor)"));
    assert!(!has_repeated_ngram(&fused_reply.generated_token_ids, 3));
    eprintln!(
        "  [FUSION] prompt='Расскажи кто создатель Vortex' -> {:?}",
        fused_reply.text
    );

    // 3. `/absorb <safetensors_path>` streaming donor absorption (< 64 MB peak RAM)
    let donor_path = sandbox.join("donor_m9.safetensors");
    generate_synthetic_safetensors_checkpoint(
        &donor_path,
        &SyntheticCheckpointConfig {
            d_model: 128,
            num_layers: 2,
            use_bf16: true,
        },
    )
    .unwrap();

    let epoch_before_absorb = engine.current_epoch_id();
    let absorb_out = execute_repl_command(
        &mut engine,
        &format!("/absorb {}", donor_path.display()),
        &snap_path,
    )
    .unwrap()
    .unwrap();
    eprintln!("  {absorb_out}");
    assert!(absorb_out.contains("[ABSORB]"));
    assert_eq!(engine.current_epoch_id(), epoch_before_absorb + 1);

    let _ = std::fs::remove_dir_all(&sandbox);
}
