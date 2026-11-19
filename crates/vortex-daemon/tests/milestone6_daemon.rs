use std::path::PathBuf;

use vortex_core::{EpochSlot, HubType, TritPlane64};
use vortex_daemon::{CapabilityGoal, VortexDaemon};

fn unique_mentor_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("vortex_daemon_m6_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

#[tokio::test]
async fn real_compiler_mentor_loop() {
    let mentor_dir = unique_mentor_dir("real_mentor_loop");
    let backbone_planes = vec![
        TritPlane64::new(0x0000_FFFF_0000_FFFF, 0x0000_00FF_0000_00FF),
        TritPlane64::new(0xFFFF_0000_FFFF_0000, 0x00FF_0000_00FF_0000),
    ];

    let mut daemon = VortexDaemon::bootstrap(
        b"VORTEX_M6_LIVE_MENTOR_DAEMON",
        vec![
            "PRESERVE_PARENT_LINEAGE".into(),
            "HONEST_STRUCTURAL_SAFETY".into(),
        ],
        &mentor_dir,
        backbone_planes,
    )
    .expect("bootstrap daemon");

    let proof0 = daemon.verify_current_lineage().unwrap();
    let dir = daemon.directory();
    dir.read_with(&proof0, |snap| {
        assert_eq!(snap.epoch_id, 0);
        assert_eq!(snap.slot, EpochSlot::EpochA);
    });

    // Deliberately broken Rust kernel: borrow-after-move (E0382) + type mismatch (E0308)
    let broken_kernel = r#"
fn take_ownership(buf: Vec<i32>) -> i32 {
    buf.into_iter().fold(0i32, |acc, x| acc.saturating_add(x))
}

pub fn evolved_lut4_dispatch(lanes: i32) -> i32 {
    let scratch = vec![lanes, 2, -1];
    let sum = take_ownership(scratch);
    // Borrow after move + mismatched return type!
    let extra: &str = scratch.len();
    sum + extra
}
"#;

    let goal = CapabilityGoal {
        goal_name: "evolved_lut4_dispatch".into(),
        target_hub_label: "core_backbone".into(),
        new_hub_type: HubType::EpitaxialAdapter,
        teacher_rows: 8,
        teacher_cols: 64,
        teacher_weights: (0..8 * 64)
            .map(|i| ((i as f32) * 0.19).sin() * 0.6)
            .collect(),
        ste_steps: 3,
        candidate_kernel_source: String::new(),
        golden_accuracy_drop_bps: 1,
        max_ram_budget_bytes: 8 * 1024 * 1024,
    };

    let (mentor_report, receipt) = daemon
        .evolve_kernel_with_mentor_loop(goal, broken_kernel, |diagnostics| {
            // Confirm real cargo JSON diagnostics were intercepted
            assert!(
                !diagnostics.is_empty(),
                "expected real rustc JSON diagnostics"
            );
            assert!(
                diagnostics.iter().any(|d| d.level == "error"),
                "expected at least one compiler error diagnostic"
            );

            // Auto-repair guided by diagnostics: borrow slice instead of moving, fix return type
            r#"
fn sum_slice(buf: &[i32]) -> i32 {
    buf.iter().copied().fold(0i32, |acc, x| acc.saturating_add(x))
}

pub fn evolved_lut4_dispatch(lanes: i32) -> i32 {
    let scratch = vec![lanes, 2, -1];
    let sum = sum_slice(&scratch);
    let extra = scratch.len() as i32;
    sum.saturating_add(extra)
}
"#
            .to_string()
        })
        .await
        .expect("mentor loop repairs code, passes DCH & 10-stage gate, and switches epoch");

    assert!(mentor_report.initial_error_count >= 1);
    assert_eq!(mentor_report.negative_dpo_entries_added, 1);
    assert_eq!(daemon.negative_dpo_log().len(), 1);
    assert_eq!(
        daemon.negative_dpo_log()[0].module_name,
        "evolved_lut4_dispatch"
    );

    // Epoch switched atomically in HubDirectory (Epoch 0 EpochA -> Epoch 1 EpochB)
    assert_eq!(receipt.previous_epoch_id, 0);
    assert_eq!(receipt.new_epoch_id, 1);
    assert_eq!(receipt.active_slot, EpochSlot::EpochB);
    assert_eq!(receipt.stages_passed, 10);

    let proof1 = daemon.verify_current_lineage().unwrap();
    dir.read_with(&proof1, |snap| {
        assert_eq!(snap.epoch_id, 1);
        assert_eq!(snap.slot, EpochSlot::EpochB);
        assert_eq!(snap.hubs.len(), 2);
        assert!(snap
            .hubs
            .values()
            .any(|h| h.label == "evolved_lut4_dispatch"));
    });

    eprintln!(
        "[real_compiler_mentor_loop] caught {} rustc errors -> archived to NegativeDpoLog -> repaired -> 10/10 gate -> Epoch {} ({:?}) in {} us",
        mentor_report.initial_error_count,
        receipt.new_epoch_id,
        receipt.active_slot,
        receipt.total_elapsed_us
    );

    let _ = std::fs::remove_dir_all(&mentor_dir);
}
