use std::path::PathBuf;

use tokio::sync::oneshot;
use vortex_core::{tdot_zskip_slice, EpochSlot, HubType, TritPlane64};
use vortex_daemon::{spawn_daemon, CapabilityGoal, DaemonCommand, DaemonError, VortexDaemon};
use vortex_gate::MutationException;

fn unique_mentor_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("vortex_daemon_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

#[tokio::test]
async fn test_daemon_acquires_vision_patch_encoder_and_switches_epoch_atomically() {
    let mentor_dir = unique_mentor_dir("e2e");

    let backbone_planes = vec![
        TritPlane64::new(0x0000_FFFF_0000_FFFF, 0x0000_00FF_0000_00FF),
        TritPlane64::new(0xFFFF_0000_FFFF_0000, 0x00FF_0000_00FF_0000),
    ];
    let probe_backbone = vec![
        TritPlane64::new(0x0000_FFFF_0000_FFFF, 0),
        TritPlane64::new(0xFFFF_0000_FFFF_0000, 0),
    ];

    let daemon = VortexDaemon::bootstrap(
        b"VORTEX_MILESTONE_5_E2E",
        vec![
            "PRESERVE_PARENT_LINEAGE".into(),
            "HONEST_STRUCTURAL_SAFETY".into(),
        ],
        &mentor_dir,
        backbone_planes.clone(),
    )
    .expect("bootstrap daemon");

    let proof0 = daemon.verify_current_lineage().unwrap();
    let dir = daemon.directory();

    // Record baseline backbone evaluation in Epoch 0 (EpochA)
    let (base_epoch, base_slot, base_dot) = dir.read_with(&proof0, |snap| {
        let entry = snap.hubs.values().next().unwrap();
        let planes = snap.read_hub_planes(entry.handle).unwrap();
        let (dot, _, trap) = tdot_zskip_slice(&planes, &probe_backbone).unwrap();
        assert!(!trap);
        (snap.epoch_id, snap.slot, dot)
    });
    assert_eq!(base_epoch, 0);
    assert_eq!(base_slot, EpochSlot::EpochA);

    let (tx, dir, join) = spawn_daemon(daemon);

    // 1. Submit "Acquire Vision Patch Encoder" (d = 384 teacher matrix -> padded 512)
    let rows = 16usize;
    let cols = 384usize;
    let teacher_weights: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let r = i / cols;
            let c = i % cols;
            ((r as f32) * 0.23 + (c as f32) * 0.11).sin()
        })
        .collect();

    let (reply_tx, reply_rx) = oneshot::channel();
    tx.send(DaemonCommand::AcquireCapability {
        goal: CapabilityGoal {
            goal_name: "Acquire Vision Patch Encoder".into(),
            target_hub_label: "core_backbone".into(),
            new_hub_type: HubType::VisionPatchEncoder,
            teacher_rows: rows,
            teacher_cols: cols,
            teacher_weights,
            ste_steps: 4,
            candidate_kernel_source: r#"
pub fn vision_patch_encoder(x: i32, bias: i32) -> i32 {
    x.saturating_add(bias)
}
"#
            .into(),
            golden_accuracy_drop_bps: 2,
            max_ram_budget_bytes: 4 * 1024 * 1024,
        },
        reply: reply_tx,
    })
    .await
    .unwrap();

    let receipt1 = reply_rx.await.unwrap().expect("capability acquired");
    assert_eq!(receipt1.previous_epoch_id, 0);
    assert_eq!(receipt1.new_epoch_id, 1);
    assert_eq!(receipt1.active_slot, EpochSlot::EpochB);
    assert_eq!(receipt1.stages_passed, 10);
    assert_eq!(receipt1.crystallized_planes, 16 * 8); // 16 rows * (512/64) planes

    // Verify Epoch 1 active snapshot has 2 hubs and 0.0% forgetting on core_backbone
    dir.read_with(&proof0, |snap| {
        assert_eq!(snap.epoch_id, 1);
        assert_eq!(snap.slot, EpochSlot::EpochB);
        assert_eq!(snap.hubs.len(), 2);

        let backbone = snap
            .hubs
            .values()
            .find(|h| h.label == "core_backbone")
            .expect("backbone preserved");
        let planes = snap.read_hub_planes(backbone.handle).unwrap();
        let (dot_after, _, _) = tdot_zskip_slice(&planes, &probe_backbone).unwrap();
        assert_eq!(dot_after, base_dot);
    });

    // 2. Submit a forbidden/unsafe goal -> rejected by 10-stage gate, active epoch stays at Epoch 1 (EpochB)
    let (bad_tx, bad_rx) = oneshot::channel();
    tx.send(DaemonCommand::AcquireCapability {
        goal: CapabilityGoal {
            goal_name: "Rogue Unsafe Kernel".into(),
            target_hub_label: "core_backbone".into(),
            new_hub_type: HubType::Custom,
            teacher_rows: 4,
            teacher_cols: 64,
            teacher_weights: vec![0.5; 256],
            ste_steps: 2,
            candidate_kernel_source: "pub fn bad() -> i32 { unsafe { 1 } }".into(),
            golden_accuracy_drop_bps: 0,
            max_ram_budget_bytes: 1024 * 1024,
        },
        reply: bad_tx,
    })
    .await
    .unwrap();

    let bad_res = bad_rx.await.unwrap();
    assert!(matches!(
        bad_res,
        Err(DaemonError::Gate(MutationException::ForbiddenUnsafeCode { .. }))
    ));

    let (inspect_tx, inspect_rx) = oneshot::channel();
    tx.send(DaemonCommand::InspectActiveEpoch { reply: inspect_tx })
        .await
        .unwrap();
    let (epoch_now, slot_now, hub_count_now) = inspect_rx.await.unwrap();
    assert_eq!((epoch_now, slot_now, hub_count_now), (1, EpochSlot::EpochB, 2));

    // 3. Submit a second valid capability -> atomically flips back to EpochA at Epoch 2
    let (reply2_tx, reply2_rx) = oneshot::channel();
    tx.send(DaemonCommand::AcquireCapability {
        goal: CapabilityGoal {
            goal_name: "Acquire Audio State Router".into(),
            target_hub_label: "core_backbone".into(),
            new_hub_type: HubType::EpitaxialAdapter,
            teacher_rows: 8,
            teacher_cols: 64,
            teacher_weights: vec![-0.42; 512],
            ste_steps: 3,
            candidate_kernel_source: "pub fn audio_route(v: i32) -> i32 { v >> 1 }".into(),
            golden_accuracy_drop_bps: 1,
            max_ram_budget_bytes: 1024 * 1024,
        },
        reply: reply2_tx,
    })
    .await
    .unwrap();

    let receipt2 = reply2_rx.await.unwrap().expect("second capability acquired");
    assert_eq!(receipt2.previous_epoch_id, 1);
    assert_eq!(receipt2.new_epoch_id, 2);
    assert_eq!(receipt2.active_slot, EpochSlot::EpochA);
    assert_eq!(receipt2.stages_passed, 10);

    tx.send(DaemonCommand::Shutdown).await.unwrap();
    join.await.unwrap();
    let _ = std::fs::remove_dir_all(&mentor_dir);
}
