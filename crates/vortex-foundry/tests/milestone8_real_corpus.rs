use std::path::PathBuf;

use vortex_foundry::{CorpusTrainer, CorpusTrainerConfig};

#[test]
fn milestone8_real_corpus_crystallization_reduces_loss_and_learns_rust_syntax() {
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    let trainer = CorpusTrainer::new(CorpusTrainerConfig::default());

    let artifact = trainer
        .train_and_crystallize(&workspace_root)
        .expect("real corpus training & crystallization succeeds");

    assert!(artifact.source_files_count >= 1);
    assert!(artifact.corpus_bytes_len >= 4096);

    eprintln!(
        "\n[milestone8_real_corpus] corpus={} B ({} subword tokens: train={}, val={}, vocab={}) across {} .rs files + manifesto",
        artifact.corpus_bytes_len,
        artifact.corpus_tokens_len,
        artifact.train_tokens_len,
        artifact.val_tokens_len,
        artifact.vocab_size,
        artifact.source_files_count
    );
    for m in &artifact.epoch_metrics {
        eprintln!(
            "  epoch {:>2}: train_ce={:.4} (PPL={:.2}) | val_ce={:.4} (PPL={:.2})",
            m.epoch, m.train_ce_loss, m.train_perplexity, m.val_ce_loss, m.val_perplexity
        );
    }
    eprintln!(
        "  crystallized ternary: train_ce={:.4} (PPL={:.2}) | val_ce={:.4} (PPL={:.2}) | fractal_lm={} B | semantic_nodes={}",
        artifact.crystallized_ce_loss,
        artifact.crystallized_perplexity,
        artifact.crystallized_val_ce_loss,
        artifact.crystallized_val_perplexity,
        artifact.fractal_lm.compressed_bytes(),
        artifact.semantic_nodes.len(),
    );
    eprintln!("  sample BEFORE: {:?}", artifact.sample_before);
    eprintln!("  sample AFTER : {:?}", artifact.sample_after);

    assert!(
        artifact.train_ce_loss < artifact.initial_ce_loss * 0.65,
        "expected strong train CE loss drop: {} -> {}",
        artifact.initial_ce_loss,
        artifact.train_ce_loss
    );
    assert!(
        artifact.crystallized_ce_loss < artifact.initial_ce_loss,
        "expected crystallized CE loss ({}) < initial ({})",
        artifact.crystallized_ce_loss,
        artifact.initial_ce_loss
    );
    assert!(
        artifact.crystallized_perplexity < artifact.initial_perplexity * 0.5,
        "expected crystallized perplexity ({}) << initial ({})",
        artifact.crystallized_perplexity,
        artifact.initial_perplexity
    );
}
