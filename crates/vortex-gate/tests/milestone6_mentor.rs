use std::path::PathBuf;

use vortex_core::{CoreIdentityVault, GenesisRoot, LineageDag};
use vortex_gate::{
    DistilledContradictionHypergraph, MutationException, MutationProposal, RustcMentor,
    StateSignature, TenStageGate, TernaryKernel,
};

fn unique_sandbox_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vortex_gate_m6_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn test_dynamic_kernel_dispatch_batch1_vs_batch64_and_parity_gate() {
    let sandbox = unique_sandbox_dir("dispatch");
    let gate = TenStageGate::new(
        DistilledContradictionHypergraph::with_seed_hyperedges(),
        RustcMentor::new(&sandbox),
    );

    let ref_out = [12.0f32, -7.0, 3.0, 0.0];
    let zskip_out = [12.0f32, -7.0, 3.0, 0.0];
    let lut4_out = [12.0f32, -7.0, 3.0, 0.0];

    // Small batch (Batch = 1) -> dispatches to ZSkip64
    let d1 = gate
        .select_kernel_for_batch(1, false, &ref_out, &zskip_out, &lut4_out, 2_380, 62_910)
        .expect("batch=1 dispatch passes parity");
    assert_eq!(d1.selected_kernel, TernaryKernel::ZSkip64);
    assert!(d1.max_abs_diff < 1e-7);

    // Large batch (Batch = 64) or continuous f32 activations -> dispatches to Lut4Tmac
    let d64 = gate
        .select_kernel_for_batch(64, false, &ref_out, &zskip_out, &lut4_out, 143_770, 212_800)
        .expect("batch=64 dispatch passes parity");
    assert_eq!(d64.selected_kernel, TernaryKernel::Lut4Tmac);
    assert!(d64.max_abs_diff < 1e-7);

    let df32 = gate
        .select_kernel_for_batch(4, true, &ref_out, &zskip_out, &lut4_out, 10_000, 95_000)
        .expect("continuous f32 activations route to Lut4Tmac");
    assert_eq!(df32.selected_kernel, TernaryKernel::Lut4Tmac);

    // Parity violation >= 1e-7 must be rejected!
    let bad_lut = [12.001f32, -7.0, 3.0, 0.0];
    let err = gate
        .select_kernel_for_batch(64, false, &ref_out, &zskip_out, &bad_lut, 1000, 900)
        .unwrap_err();
    assert!(matches!(err, MutationException::ParityFailure { .. }));

    let _ = std::fs::remove_dir_all(&sandbox);
}

#[test]
fn real_compiler_mentor_loop() {
    let sandbox = unique_sandbox_dir("mentor_loop");
    let vault = CoreIdentityVault::new(vec!["HONEST_STRUCTURAL_SAFETY".into()]);
    let genesis = GenesisRoot::mint(b"VORTEX_M6_MENTOR_GATE", &vault, 1_760_000_500);
    let mut dag = LineageDag::new(genesis, &vault).unwrap();
    dag.append_epoch(1, 0, b"candidate_lut4_kernel_v1", &vault)
        .unwrap();

    let mut gate = TenStageGate::new(
        DistilledContradictionHypergraph::with_seed_hyperedges(),
        RustcMentor::new(&sandbox),
    );

    // Deliberate Rust borrow-checker & type error:
    // Moving `buf` into `consume(buf)` and borrowing `&buf` afterwards (E0382) + wrong return type (E0308).
    let broken_rs = r#"
fn consume(v: Vec<i32>) -> i32 {
    v.into_iter().sum()
}

pub fn adaptive_lut_kernel(seed: i32) -> i32 {
    let buf = vec![seed, 1, -1];
    let total = consume(buf);
    let len_after_move = buf.len();
    (total, len_after_move)
}
"#;

    let first_err = gate
        .mentor
        .verify_candidate_module("adaptive_lut_kernel", broken_rs)
        .unwrap_err();
    match &first_err {
        MutationException::RustcCheckFailed {
            error_count,
            diagnostics,
        } => {
            assert!(*error_count >= 1);
            assert!(
                diagnostics.iter().any(|d| {
                    matches!(d.code.as_deref(), Some("E0382") | Some("E0308"))
                }),
                "expected real E0382/E0308 rustc JSON diagnostic, got {diagnostics:?}"
            );
        }
        other => panic!("expected RustcCheckFailed, got {other:?}"),
    }

    // Verify failure was archived in NegativeDpoLog
    assert_eq!(gate.mentor.negative_dpo_log().len(), 1);
    let dpo = &gate.mentor.negative_dpo_log()[0];
    assert_eq!(dpo.module_name, "adaptive_lut_kernel");
    assert!(!dpo.diagnostics.is_empty());

    // Repair guided by rustc JSON diagnostics -> valid safe Rust
    let repaired_rs = r#"
fn borrow_sum(v: &[i32]) -> i32 {
    v.iter().copied().sum()
}

pub fn adaptive_lut_kernel(seed: i32) -> i32 {
    let buf = vec![seed, 1, -1];
    let total = borrow_sum(&buf);
    let len_after_borrow = buf.len() as i32;
    total.saturating_add(len_after_borrow)
}
"#;

    let ref_out = [1.0f32, -2.0, 3.0];
    let cand_out = [1.0f32, -2.0, 3.0];
    let proposal = MutationProposal {
        module_name: "adaptive_lut_kernel".into(),
        candidate_source: repaired_rs.into(),
        target_epoch_id: 1,
        lineage_dag: &dag,
        identity_vault: &vault,
        initial_state: StateSignature::new(StateSignature::BIT_MUTATION_ACTIVE),
        lookahead_deltas: [0, 0, 0, 0, StateSignature::BIT_HOTSWAP_COMMITTED],
        hardware_traps_present: false,
        epitaxial_collision_free: true,
        reference_outputs: &ref_out,
        candidate_outputs: &cand_out,
        golden_accuracy_drop_bps: 0,
        baseline_batch1_ns: 2000,
        candidate_batch1_ns: 600,
        estimated_ram_bytes: 32_768,
        max_ram_budget_bytes: 64 * 1024 * 1024,
        sandbox_fuel_ok: true,
    };

    let approval = gate
        .evaluate(&proposal)
        .expect("repaired candidate passes rustc, 5-step DCH, and all 10 stages");
    assert_eq!(approval.stages_passed.len(), 10);

    let _ = std::fs::remove_dir_all(&sandbox);
}
