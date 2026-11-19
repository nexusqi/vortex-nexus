use std::path::PathBuf;

use vortex_core::EpochSlot;
use vortex_daemon::{ResonanceConfig, VortexResonanceEngine};

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("vortex_m7_live_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

#[test]
fn milestone7_live_metabolism() {
    let sandbox = unique_dir("metabolism");
    let cfg = ResonanceConfig {
        vocab_size: 256,
        d_model: 128,
        n_layers: 2,
        n_heads: 4,
        ffn_dim: 128,
        ste_steps: 2,
    };

    // 1. Boot VortexResonanceEngine in Epoch 0 (EpochA) and run baseline generation
    let mut engine = VortexResonanceEngine::bootstrap(cfg, None, &sandbox)
        .expect("bootstrap live resonance engine");
    assert_eq!(engine.current_epoch_id(), 0);

    // Legacy prompts (tokens < 200 exercise only legacy nz==1 lanes in surgical_fact_hub)
    let legacy_prompt_a: &[u16] = &[11, 22, 33];
    let legacy_prompt_b: &[u16] = &[55, 77, 99];
    let (legacy_tok_a_before, legacy_logits_a_before, _) =
        engine.forward_batch(&[legacy_prompt_a]).unwrap();
    let (legacy_tok_b_before, legacy_logits_b_before, _) =
        engine.forward_batch(&[legacy_prompt_b]).unwrap();

    // Fact/rule trigger prompt (token >= 200 queries epitaxial lanes)
    let fact_prompt: &[u16] = &[240];
    let (fact_tok_before, _, _) = engine.forward_batch(&[fact_prompt]).unwrap();
    let new_fact_target_token: u16 = 213;
    assert_ne!(
        fact_tok_before[0], new_fact_target_token,
        "target token should not dominate before epitaxial learning"
    );

    // 2. Live surgical learning via EpitaxialAppend (`vortex-surgeon`) into nz == 0 slots -> Epoch 1 (EpochB)
    let (slot_after_surgery, bits_added) = engine
        .epitaxial_append_fact_rule(new_fact_target_token)
        .expect("epitaxial fact append succeeds");
    assert_eq!(slot_after_surgery, EpochSlot::EpochB);
    assert_eq!(engine.current_epoch_id(), 1);
    assert!(bits_added > 0);

    // Verify 0.0% catastrophic forgetting on legacy prompts (exact bit-for-bit logits parity!)
    let (legacy_tok_a_after, legacy_logits_a_after, _) =
        engine.forward_batch(&[legacy_prompt_a]).unwrap();
    let (legacy_tok_b_after, legacy_logits_b_after, _) =
        engine.forward_batch(&[legacy_prompt_b]).unwrap();
    assert_eq!(legacy_tok_a_after, legacy_tok_a_before);
    assert_eq!(legacy_tok_b_after, legacy_tok_b_before);
    assert_eq!(legacy_logits_a_after, legacy_logits_a_before);
    assert_eq!(legacy_logits_b_after, legacy_logits_b_before);

    // Verify the newly learned epitaxial fact token fires reliably on the trigger prompt
    let (fact_tok_after, _, _) = engine.forward_batch(&[fact_prompt]).unwrap();
    assert_eq!(
        fact_tok_after[0], new_fact_target_token,
        "new token-pattern must be learned via EpitaxialAppend"
    );

    // 3. Live compiler-anchored kernel evolution (`evolve_with_sparsity_permuter`):
    //    - Feeds a broken candidate first -> real cargo check JSON diagnostics -> NegativeDpoLog
    //    - Verifies fixed SparsityColumnPermuter kernel through cargo check + 5-step DCH + 10-stage gate
    //    - Atomically swaps active HubDirectory back to EpochA (Epoch 2) while generation stays online!
    let broken_perm_kernel = r#"
pub fn permute_sparse_lanes(lanes: Vec<i8>, perm_idx: &[u16]) -> Vec<i8> {
    let out: Vec<i8> = perm_idx
        .iter()
        .map(|&orig| lanes[orig as usize])
        .collect();
    // Deliberate use-after-move / type mismatch caught by real cargo check
    let _len: &str = lanes.len();
    out
}
"#;

    let (slot_after_evolve, stages_passed, captured_diags) = engine
        .evolve_with_sparsity_permuter(Some(broken_perm_kernel))
        .expect("live compiler mentor evolution succeeds");

    assert!(!captured_diags.is_empty());
    assert_eq!(engine.negative_dpo_count(), 1);
    assert_eq!(stages_passed, 10);
    assert_eq!(slot_after_evolve, EpochSlot::EpochA);
    assert_eq!(engine.current_epoch_id(), 2);

    // Continue generating tokens seamlessly on the evolved live engine
    let (post_evolve_seqs, post_tps, post_zskip) = engine
        .generate_tokens(&[vec![11, 22, 33], vec![240]], 3)
        .expect("generation continues seamlessly after live epoch swap");
    assert_eq!(post_evolve_seqs.len(), 2);
    assert_eq!(post_evolve_seqs[0].len(), 6);
    assert_eq!(post_evolve_seqs[1][1], new_fact_target_token);
    assert!(post_tps > 0.0);

    eprintln!(
        "[milestone7_live_metabolism] surgery(+{} epitaxial bits, 0.0% forgetting) -> mentor(caught {} rustc errors, DPO={}) -> 10/10 gate -> Epoch {} ({:?}) | live post-swap gen={:.1} tok/s (zskip={})",
        bits_added,
        captured_diags.len(),
        engine.negative_dpo_count(),
        engine.current_epoch_id(),
        slot_after_evolve,
        post_tps,
        post_zskip
    );

    let _ = std::fs::remove_dir_all(&sandbox);
}
