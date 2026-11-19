use std::fs::OpenOptions;
use std::io::Write;
use std::sync::{Arc, Barrier};
use std::thread;

use vortex_core::{
    tdot_zskip_64, tdot_zskip_slice, CoreError, CoreIdentityVault, EpochArena, EpochHeader,
    EpochSlot, GenesisRoot, HubDirectory, HubEntry, HubHandle, HubType, LineageDag, LineageError,
    LineageVerified, Trit, TritPlane64,
};

#[test]
fn test_trit_plane_encoding_and_hardware_trap_invariant() {
    let mut vals = [0i8; 64];
    vals[0] = 1;
    vals[1] = -1;
    vals[7] = 1;
    vals[63] = -1;

    let plane = TritPlane64::from_trits(&vals).expect("valid trits");
    assert!(!plane.has_trap());
    assert_eq!(plane.active_count(), 4);
    assert_eq!(plane.get(0).unwrap(), Trit::PosOne);
    assert_eq!(plane.get(1).unwrap(), Trit::NegOne);
    assert_eq!(plane.get(2).unwrap(), Trit::Zero);
    assert_eq!(plane.get(63).unwrap(), Trit::NegOne);

    let decoded = plane.to_trits();
    for i in 0..64 {
        assert_eq!(decoded[i], Some(vals[i]));
    }

    // Reject invalid i8 value
    let mut bad = [0i8; 64];
    bad[5] = 2;
    assert!(matches!(
        TritPlane64::from_trits(&bad),
        Err(CoreError::InvalidTritValue(2))
    ));

    // Hardware trap invariant: nz == 0 && sign == 1
    let token = TritPlane64::epoch_switch_token();
    assert!(token.has_trap());
    assert_eq!(token.get(0).unwrap(), Trit::ControlTrap);
    assert!(matches!(
        TritPlane64::checked_new(0, 1),
        Err(CoreError::HardwareTrapDetected { lane_mask: 1 })
    ));

    let mut mutable = plane;
    mutable.set(10, Trit::ControlTrap).unwrap();
    assert_eq!(mutable.trap_mask(), 1u64 << 10);
}

#[test]
fn test_tdot_zskip_64_parity_and_zero_skip() {
    let mut w_vals = [0i8; 64];
    let mut s_vals = [0i8; 64];

    for i in 0..64 {
        w_vals[i] = match i % 5 {
            0 => 1,
            1 => -1,
            _ => 0,
        };
        s_vals[i] = match i % 3 {
            0 => 1,
            1 => -1,
            _ => 0,
        };
    }

    let expected: i16 = w_vals
        .iter()
        .zip(s_vals.iter())
        .map(|(&w, &s)| (w * s) as i16)
        .sum();

    let w_plane = TritPlane64::from_trits(&w_vals).unwrap();
    let s_plane = TritPlane64::from_trits(&s_vals).unwrap();

    let (dot, skipped, trap) = tdot_zskip_64(w_plane.nz, w_plane.sign, s_plane.nz, s_plane.sign);
    assert_eq!(dot, expected);
    assert!(!skipped);
    assert!(!trap);

    // Disjoint active lanes -> Zero-Skip!
    let w_disjoint = TritPlane64::new(0x0000_0000_FFFF_FFFF, 0);
    let s_disjoint = TritPlane64::new(0xFFFF_FFFF_0000_0000, 0xFFFF_FFFF_0000_0000);
    let (dot_z, skipped_z, trap_z) = tdot_zskip_64(
        w_disjoint.nz,
        w_disjoint.sign,
        s_disjoint.nz,
        s_disjoint.sign,
    );
    assert_eq!(dot_z, 0);
    assert!(skipped_z);
    assert!(!trap_z);

    // Trap propagation on weight plane even if zero-skipped
    let trap_plane = TritPlane64::epoch_switch_token();
    let (dot_t, skipped_t, trap_t) =
        tdot_zskip_64(trap_plane.nz, trap_plane.sign, s_plane.nz, s_plane.sign);
    assert_eq!(dot_t, 0);
    assert!(skipped_t);
    assert!(trap_t);

    // Multi-plane slice check
    let (total, skipped_blocks, any_trap) =
        tdot_zskip_slice(&[w_plane, w_disjoint], &[s_plane, s_disjoint]).unwrap();
    assert_eq!(total, expected as i32);
    assert_eq!(skipped_blocks, 1);
    assert!(!any_trap);
}

#[test]
fn test_hub_handle_bit_packing() {
    let h = HubHandle::from_typed(0xABCD, HubType::VisionPatchEncoder, 0x1234_5678);
    assert_eq!(h.epoch_id(), 0xABCD);
    assert_eq!(h.hub_type(), HubType::VisionPatchEncoder);
    assert_eq!(h.hub_type_raw(), 5);
    assert_eq!(h.arena_offset(), 0x1234_5678);

    let max_h = HubHandle::new(u16::MAX, u16::MAX, u32::MAX);
    assert_eq!(max_h.epoch_id(), u16::MAX);
    assert_eq!(max_h.hub_type_raw(), u16::MAX);
    assert_eq!(max_h.arena_offset(), u32::MAX);
    assert_eq!(max_h.as_u64(), u64::MAX);
}

#[test]
fn test_lineage_dag_blake3_verification_and_tamper_rejection() {
    assert_eq!(std::mem::size_of::<LineageVerified>(), 0);

    let vault = CoreIdentityVault::new(vec![
        "PRESERVE_PARENT_LINEAGE".to_string(),
        "HONEST_STRUCTURAL_SAFETY".to_string(),
    ]);
    let genesis = GenesisRoot::mint(b"NEXUSQI_VORTEX_MAINNET", &vault, 1_760_000_000);
    let mut dag = LineageDag::new(genesis.clone(), &vault).unwrap();

    dag.append_epoch(1, 0, b"add_hub:dense_0", &vault).unwrap();
    dag.append_epoch(2, 1, b"epitaxial_append:vision_patch", &vault)
        .unwrap();

    let _proof = dag.verify_lineage(2, &vault).expect("valid 3-epoch chain");

    // Tampered identity commitment must fail vault probe
    let mut tampered_dag = dag.clone();
    let mut bad_header = tampered_dag.get(2).unwrap().clone();
    bad_header.identity_commitment[0] ^= 0xFF;
    tampered_dag.insert_unverified_header(bad_header);
    assert_eq!(
        tampered_dag.verify_lineage(2, &vault),
        Err(LineageError::IdentityVaultProbeFailed(2))
    );

    // Tampered topology delta hash without updating epoch_hash must fail BLAKE3 check
    let mut hash_tamper_dag = dag.clone();
    let mut bad_hash_header = hash_tamper_dag.get(1).unwrap().clone();
    bad_hash_header.topology_delta_hash[3] ^= 0x01;
    hash_tamper_dag.insert_unverified_header(bad_hash_header);
    assert_eq!(
        hash_tamper_dag.verify_lineage(2, &vault),
        Err(LineageError::EpochHashMismatch(1))
    );

    // Broken parent hash link must fail
    let mut parent_tamper_dag = dag.clone();
    let orphan = EpochHeader::new(
        3,
        Some(2),
        [0xAA; 32],
        genesis.root_hash,
        b"rogue",
        vault.commitment_hash(),
    );
    parent_tamper_dag.insert_unverified_header(orphan);
    assert_eq!(
        parent_tamper_dag.verify_lineage(3, &vault),
        Err(LineageError::ParentHashMismatch(3))
    );
}

#[test]
fn test_epoch_arena_cow_isolation() {
    let mut arena0 = EpochArena::new_anon(16).unwrap();
    let p0 = TritPlane64::new(0b1111, 0b0101);
    let p1 = TritPlane64::new(0b1010, 0b0010);
    let offset = arena0.alloc_planes(&[p0, p1]).unwrap();
    assert_eq!(offset, 0);

    // Fork CoW arena and mutate fork; original arena must remain unchanged
    let mut arena1 = arena0.fork_cow().unwrap();
    let p_new = TritPlane64::new(0xFF, 0x0F);
    arena1.write_planes_at(offset, &[p_new, p1]).unwrap();

    assert_eq!(arena0.read_planes(offset, 2).unwrap(), vec![p0, p1]);
    assert_eq!(arena1.read_planes(offset, 2).unwrap(), vec![p_new, p1]);

    // File-backed MAP_PRIVATE CoW test
    let tmp_path = std::env::temp_dir().join(format!(
        "vortex_cow_test_{}.bin",
        std::process::id()
    ));
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)
            .unwrap();
        let bytes = [0x11u8; 32];
        f.write_all(&bytes).unwrap();
    }

    let mut file_cow = EpochArena::open_file_cow(&tmp_path, 32).unwrap();
    let _off = file_cow.alloc_planes(&[p_new]).unwrap();
    let on_disk = std::fs::read(&tmp_path).unwrap();
    assert_eq!(on_disk, vec![0x11u8; 32]);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_double_buffered_rcu_hub_directory_switching() {
    let vault = CoreIdentityVault::new(vec!["CORE_AXIOM_0".to_string()]);
    let genesis = GenesisRoot::mint(b"VORTEX_RCU_TEST", &vault, 1_760_000_001);
    let mut dag = LineageDag::new(genesis, &vault).unwrap();

    let proof0 = dag.verify_lineage(0, &vault).unwrap();

    let mut arena_a = EpochArena::new_anon(8).unwrap();
    let w_a = TritPlane64::new(0x00FF, 0x0000); // 8 x +1
    let off_a = arena_a.alloc_planes(&[w_a]).unwrap();
    let handle_a = HubHandle::from_typed(0, HubType::DenseTernary, off_a);

    let dir = Arc::new(HubDirectory::new(
        &proof0,
        0,
        arena_a,
        vec![HubEntry {
            handle: handle_a,
            plane_count: 1,
            label: "hub_epoch_0".to_string(),
        }],
    ));

    let input = [TritPlane64::new(0x00FF, 0x0000)];
    assert_eq!(dir.eval_hub_dot(&proof0, handle_a, &input).unwrap().0, 8);

    // Prepare Epoch 1 -> EpochB
    dag.append_epoch(1, 0, b"flip_weights_to_neg", &vault)
        .unwrap();
    let proof1 = dag.verify_lineage(1, &vault).unwrap();
    let mut arena_b = EpochArena::new_anon(8).unwrap();
    let w_b = TritPlane64::new(0x00FF, 0x00FF); // 8 x -1
    let off_b = arena_b.alloc_planes(&[w_b]).unwrap();
    let handle_b = HubHandle::from_typed(1, HubType::DenseTernary, off_b);

    // Concurrent readers observe consistent snapshots across EpochA -> EpochB -> EpochA swaps
    let barrier = Arc::new(Barrier::new(3));
    let mut handles = Vec::new();
    for _ in 0..2 {
        let dir_r = Arc::clone(&dir);
        let bar = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            bar.wait();
            for _ in 0..500 {
                dir_r.read_with(&proof0, |snap| {
                    match snap.epoch_id {
                        0 => assert_eq!(snap.slot, EpochSlot::EpochA),
                        1 => assert_eq!(snap.slot, EpochSlot::EpochB),
                        2 => assert_eq!(snap.slot, EpochSlot::EpochA),
                        other => panic!("unexpected epoch_id {other}"),
                    }
                    assert_eq!(snap.hubs.len(), 1);
                });
            }
        }));
    }

    barrier.wait();
    let slot1 = dir.publish_next_epoch(
        &proof1,
        1,
        arena_b,
        vec![HubEntry {
            handle: handle_b,
            plane_count: 1,
            label: "hub_epoch_1".to_string(),
        }],
    );
    assert_eq!(slot1, EpochSlot::EpochB);
    assert_eq!(dir.eval_hub_dot(&proof1, handle_b, &input).unwrap().0, -8);

    // Epoch 2 -> switches back to EpochA
    dag.append_epoch(2, 1, b"epoch2_return_a", &vault).unwrap();
    let proof2 = dag.verify_lineage(2, &vault).unwrap();
    let mut arena_a2 = EpochArena::new_anon(8).unwrap();
    let off_a2 = arena_a2.alloc_planes(&[w_a]).unwrap();
    let handle_a2 = HubHandle::from_typed(2, HubType::EpitaxialAdapter, off_a2);

    let slot2 = dir.publish_next_epoch(
        &proof2,
        2,
        arena_a2,
        vec![HubEntry {
            handle: handle_a2,
            plane_count: 1,
            label: "hub_epoch_2".to_string(),
        }],
    );
    assert_eq!(slot2, EpochSlot::EpochA);

    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(dir.eval_hub_dot(&proof2, handle_a2, &input).unwrap().0, 8);
}
