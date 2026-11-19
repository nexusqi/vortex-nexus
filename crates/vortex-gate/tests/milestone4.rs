use std::path::PathBuf;

use vortex_core::{CoreIdentityVault, GenesisRoot, LineageDag};
use vortex_gate::{
    DistilledContradictionHypergraph, MutationException, MutationProposal, RustcMentor,
    StateSignature, TenStageGate,
};

fn unique_sandbox_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vortex_gate_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn test_dch_has_10_seed_hyperedges_and_5step_causal_lookahead() {
    let dch = DistilledContradictionHypergraph::with_seed_hyperedges();
    assert_eq!(dch.hyperedges.len(), 10);

    // 1. Safe mutation trajectory passes all 5 lookahead steps
    let safe_traj = dch
        .verify_5step_lookahead(
            StateSignature::new(StateSignature::BIT_MUTATION_ACTIVE),
            &[0, 0, 0, 0, 0],
        )
        .expect("safe trajectory should pass");
    assert_eq!(safe_traj.len(), 5);

    // 2. Direct contradiction at step 3 (lineage broken + hotswap committed at step 3)
    let err_step3 = dch
        .verify_5step_lookahead(
            StateSignature::new(StateSignature::BIT_LINEAGE_BROKEN),
            &[0, 0, StateSignature::BIT_HOTSWAP_COMMITTED, 0, 0],
        )
        .unwrap_err();
    assert!(matches!(
        err_step3,
        MutationException::HypergraphContradiction {
            step_ahead: 3,
            edge_id: 1,
            ..
        }
    ));

    // 3. Multi-step causal propagation:
    // Step 1 sets BIT_STE_ALPHA_INVALID -> causal rule triggers BIT_PARITY_DRIFT_EXCESSIVE
    // Step 4 sets BIT_MUTATION_ACTIVE -> causal rule propagates BIT_HOTSWAP_COMMITTED -> triggers edge #8!
    let err_causal = dch
        .verify_5step_lookahead(
            StateSignature::default(),
            &[
                StateSignature::BIT_STE_ALPHA_INVALID,
                0,
                0,
                StateSignature::BIT_MUTATION_ACTIVE,
                0,
            ],
        )
        .unwrap_err();
    assert!(matches!(
        err_causal,
        MutationException::HypergraphContradiction {
            step_ahead: 4,
            edge_id: 8,
            ..
        }
    ));

    // 4. Shunt gain unbounded at step 2 -> causal rule sets BIT_ENERGY_COLLAPSE_RISK,
    // combined with BIT_NO_COMPENSATION_SHUNT at step 5 -> aborts at step 5 on edge #7!
    let err_step5 = dch
        .verify_5step_lookahead(
            StateSignature::default(),
            &[
                0,
                StateSignature::BIT_SHUNT_GAIN_UNBOUNDED,
                0,
                0,
                StateSignature::BIT_NO_COMPENSATION_SHUNT,
            ],
        )
        .unwrap_err();
    assert!(matches!(
        err_step5,
        MutationException::HypergraphContradiction {
            step_ahead: 5,
            edge_id: 7,
            ..
        }
    ));
}

#[test]
fn test_rustc_json_mentor_accepts_valid_and_archives_failed_dpo() {
    let sandbox = unique_sandbox_dir("mentor");
    let mut mentor = RustcMentor::new(&sandbox);

    // 1. Valid zero-unsafe Rust kernel compiles cleanly
    let valid_src = r#"
pub fn vision_patch_proj(acc: i32, delta: i32) -> i32 {
    acc.saturating_add(delta)
}
"#;
    let diags = mentor
        .verify_candidate_module("vision_patch_ok", valid_src)
        .expect("valid safe rust module should pass cargo check");
    assert!(diags.iter().all(|d| d.level != "error"));
    assert!(mentor.negative_dpo_log().is_empty());

    // 2. Broken Rust module -> parsed JSON diagnostics + negative DPO archive
    let broken_src = r#"
pub fn broken_kernel(x: i32) -> i32 {
    let y: &str = x;
    y
}
"#;
    let err = mentor
        .verify_candidate_module("vision_patch_bad", broken_src)
        .unwrap_err();
    match err {
        MutationException::RustcCheckFailed {
            error_count,
            diagnostics,
        } => {
            assert!(error_count >= 1);
            assert!(!diagnostics.is_empty());
            assert_eq!(diagnostics[0].level, "error");
            assert!(diagnostics[0].line_start.is_some());
        }
        other => panic!("unexpected error variant: {other:?}"),
    }
    assert_eq!(mentor.negative_dpo_log().len(), 1);
    assert_eq!(mentor.negative_dpo_log()[0].module_name, "vision_patch_bad");

    // 3. Unsafe code rejected immediately
    let unsafe_src = r#"
pub fn sneaky() -> i32 {
    unsafe { 42 }
}
"#;
    let unsafe_err = mentor
        .verify_candidate_module("vision_patch_unsafe", unsafe_src)
        .unwrap_err();
    assert!(matches!(
        unsafe_err,
        MutationException::ForbiddenUnsafeCode { .. }
    ));

    let _ = std::fs::remove_dir_all(&sandbox);
}

#[test]
fn test_ten_stage_filtration_pipeline_pass_and_gate_rejections() {
    let sandbox = unique_sandbox_dir("pipeline");
    let vault = CoreIdentityVault::new(vec!["HONEST_STRUCTURAL_SAFETY".into()]);
    let genesis = GenesisRoot::mint(b"VORTEX_GATE_TEST", &vault, 1_760_000_200);
    let mut dag = LineageDag::new(genesis, &vault).unwrap();
    dag.append_epoch(1, 0, b"vision_patch_encoder", &vault)
        .unwrap();

    let mut gate = TenStageGate::new(
        DistilledContradictionHypergraph::with_seed_hyperedges(),
        RustcMentor::new(&sandbox),
    );

    let ref_out = [0.25f32, -0.5, 0.75, 1.0];
    let cand_out = [0.25000001f32, -0.5, 0.75, 1.0];

    let valid_proposal = MutationProposal {
        module_name: "vision_patch_gate_ok".into(),
        candidate_source: "pub fn kernel(x: i32) -> i32 { x }".into(),
        target_epoch_id: 1,
        lineage_dag: &dag,
        identity_vault: &vault,
        initial_state: StateSignature::new(StateSignature::BIT_MUTATION_ACTIVE),
        lookahead_deltas: [0; 5],
        hardware_traps_present: false,
        epitaxial_collision_free: true,
        reference_outputs: &ref_out,
        candidate_outputs: &cand_out,
        golden_accuracy_drop_bps: 2, // 0.02 pp < 0.05 pp
        baseline_batch1_ns: 1200,
        candidate_batch1_ns: 780, // faster!
        estimated_ram_bytes: 49_152,
        max_ram_budget_bytes: 16 * 1024 * 1024,
        sandbox_fuel_ok: true,
    };

    let approval = gate.evaluate(&valid_proposal).expect("all 10 stages pass");
    assert_eq!(approval.stages_passed.len(), 10);
    assert!(approval.max_abs_diff < 1e-7);

    // Reject if Batch=1 roofline regresses (Stage 10)
    let mut slow_proposal = valid_proposal.clone();
    slow_proposal.candidate_batch1_ns = 1350;
    let err_roof = gate.evaluate(&slow_proposal).unwrap_err();
    assert!(matches!(
        err_roof,
        MutationException::RooflineRegression { .. }
    ));

    // Reject if numerical parity drifts >= 1e-7 (Stage 9)
    let bad_cand_out = [0.251f32, -0.5, 0.75, 1.0];
    let mut drift_proposal = valid_proposal;
    drift_proposal.candidate_outputs = &bad_cand_out;
    let err_parity = gate.evaluate(&drift_proposal).unwrap_err();
    assert!(matches!(
        err_parity,
        MutationException::ParityFailure { .. }
    ));

    let _ = std::fs::remove_dir_all(&sandbox);
}
