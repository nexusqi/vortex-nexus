use vortex_core::{
    tdot_zskip_slice, CoreIdentityVault, EpochArena, GenesisRoot, HubHandle, HubType, LineageDag,
    Trit, TritPlane64,
};
use vortex_surgeon::{
    planes_digest, BoundaryLock, CrystallizedHub, EpitaxialAppend, LaserAnnealPatch, LaserXorMask,
    SurgeonError, TopologicalExcise,
};

fn make_frozen_neighbor(epoch_id: u16, offset: u32, seed_nz: u64, seed_sign: u64) -> CrystallizedHub {
    let nz0 = seed_nz;
    let sign0 = seed_sign & nz0;
    let nz1 = seed_nz.rotate_left(7);
    let sign1 = seed_sign.rotate_left(3) & nz1;
    let mut hub = CrystallizedHub::new(
        HubHandle::from_typed(epoch_id, HubType::IdentityAnchor, offset),
        format!("frozen_neighbor_{offset}"),
        vec![
            TritPlane64::new(nz0, sign0),
            TritPlane64::new(nz1, sign1),
        ],
    )
    .unwrap();
    hub.frozen = true;
    hub
}

#[test]
fn test_epitaxial_append_zero_forgetting_and_collision_rejection() {
    let neighbor_a = make_frozen_neighbor(1, 0x0100, 0xFFFF_0000_FFFF_0000, 0x0F0F_0000_0F0F_0000);
    let neighbor_a_digest_before = neighbor_a.digest();

    // Base hub occupies low 16 bits in plane 0 and high 16 bits in plane 1.
    let base_planes = vec![
        TritPlane64::new(0x0000_0000_0000_FFFF, 0x0000_0000_0000_00AA),
        TritPlane64::new(0xFFFF_0000_0000_0000, 0x5555_0000_0000_0000),
    ];
    let mut target = CrystallizedHub::new(
        HubHandle::from_typed(1, HubType::DenseTernary, 0x0200),
        "core_backbone",
        base_planes.clone(),
    )
    .unwrap();

    // Probe input that tests ONLY original active lanes -> must yield identical dot product before & after!
    let legacy_probe = vec![
        TritPlane64::new(0x0000_0000_0000_FFFF, 0x0000_0000_0000_0000),
        TritPlane64::new(0xFFFF_0000_0000_0000, 0x0000_0000_0000_0000),
    ];
    let legacy_dot_before = tdot_zskip_slice(&target.planes, &legacy_probe).unwrap().0;

    // 1. Disjoint epitaxial addition succeeds
    let disjoint_add = EpitaxialAppend::new(vec![
        TritPlane64::new(0x0000_FFFF_0000_0000, 0x0000_00FF_0000_0000),
        TritPlane64::new(0x0000_0000_00FF_0000, 0x0000_0000_000F_0000),
    ]);
    let report = disjoint_add.apply(&mut target, &[&neighbor_a]).unwrap();
    assert_eq!(report.planes_touched, 2);
    assert_eq!(report.bits_added, 24);
    assert_eq!(neighbor_a.digest(), neighbor_a_digest_before);

    // 0.0% catastrophic forgetting on legacy paths
    let legacy_dot_after = tdot_zskip_slice(&target.planes, &legacy_probe).unwrap().0;
    assert_eq!(legacy_dot_before, legacy_dot_after);

    // 2. Colliding addition must fail atomically without touching target or neighbor
    let snapshot_before_err = target.planes.clone();
    let colliding_add = EpitaxialAppend::new(vec![
        TritPlane64::new(0x0000_0000_0000_0001, 0), // bit 0 already active!
        TritPlane64::ZERO,
    ]);
    let err = colliding_add.apply(&mut target, &[&neighbor_a]).unwrap_err();
    assert_eq!(
        err,
        SurgeonError::EpitaxialCollision {
            plane_idx: 0,
            collision_mask: 0x1
        }
    );
    assert_eq!(target.planes, snapshot_before_err);
    assert_eq!(neighbor_a.digest(), neighbor_a_digest_before);
}

#[test]
fn test_laser_anneal_patch_boundary_locks_and_neighbor_protection() {
    let frozen_neighbor = make_frozen_neighbor(2, 0x0040, 0xAAAA_AAAA_AAAA_AAAA, 0x0000_FFFF_0000_FFFF);
    let frozen_digest = frozen_neighbor.digest();

    let mut target = CrystallizedHub::new(
        HubHandle::from_typed(2, HubType::EpitaxialAdapter, 0x0080),
        "anneal_target",
        vec![
            TritPlane64::new(0x0000_00FF, 0x0000_000F), // lanes 0..8 active
            TritPlane64::new(0x0000_FF00, 0x0000_0F00), // lanes 8..16 active
        ],
    )
    .unwrap();

    // Boundary lock protects lanes 0..4 on plane 0 and all lanes 8..16 on plane 1.
    let lock = BoundaryLock {
        locked_hub: frozen_neighbor.handle,
        protected_lane_masks: vec![0x0000_000F, 0x0000_FF00],
        expected_neighbor_digest: frozen_digest,
    };

    // 1. Valid sparse XOR patch on unlocked lanes (flip sign on lanes 4..8 in plane 0, activate lane 0 in plane 1)
    let valid_patch = LaserAnnealPatch::new(
        vec![
            LaserXorMask {
                flip_nz: 0x0000_0000,
                flip_sign: 0x0000_00F0,
            },
            LaserXorMask {
                flip_nz: 0x0000_0001,
                flip_sign: 0x0000_0001,
            },
        ],
        vec![lock.clone()],
    );

    let report = valid_patch.apply(&mut target, &[&frozen_neighbor]).unwrap();
    assert_eq!(report.bits_flipped, 5);
    assert_eq!(target.planes[0].sign, 0x0000_00FF);
    assert_eq!(target.planes[1].get(0).unwrap(), Trit::NegOne);
    assert_eq!(frozen_neighbor.digest(), frozen_digest);

    // 2. Patch touching protected boundary lane must be rejected with zero mutation
    let pre_err_digest = target.digest();
    let violating_patch = LaserAnnealPatch::new(
        vec![
            LaserXorMask {
                flip_nz: 0x0000_0002, // touches lane 1 inside protected 0xF
                flip_sign: 0,
            },
            LaserXorMask::default(),
        ],
        vec![lock.clone()],
    );
    let err = violating_patch
        .apply(&mut target, &[&frozen_neighbor])
        .unwrap_err();
    assert!(matches!(err, SurgeonError::BoundaryLockViolation { .. }));
    assert_eq!(target.digest(), pre_err_digest);
    assert_eq!(frozen_neighbor.digest(), frozen_digest);

    // 3. Patch that would introduce hardware trap (nz=0, sign=1) must be rejected
    let trap_patch = LaserAnnealPatch::new(
        vec![
            LaserXorMask {
                flip_nz: 0x0000_0080, // turns lane 7 nz=0 while sign=1 remains!
                flip_sign: 0,
            },
            LaserXorMask::default(),
        ],
        vec![lock],
    );
    let trap_err = trap_patch
        .apply(&mut target, &[&frozen_neighbor])
        .unwrap_err();
    assert_eq!(
        trap_err,
        SurgeonError::HardwareTrapIntroduced {
            plane_idx: 0,
            trap_mask: 0x0000_0080
        }
    );
    assert_eq!(target.digest(), pre_err_digest);
}

#[test]
fn test_topological_excise_homeostatic_shift_and_shunt_bypass() {
    let frozen_neighbor = make_frozen_neighbor(3, 0x0010, 0x1234_5678_9ABC_DEF0, 0x00FF_00FF);
    let frozen_digest = frozen_neighbor.digest();
    let downstream_handle = HubHandle::from_typed(3, HubType::ShuntBypass, 0x0500);

    // 32 active weights (+1 and -1) across 2 planes
    let mut target = CrystallizedHub::new(
        HubHandle::from_typed(3, HubType::DenseTernary, 0x0200),
        "prunable_encoder",
        vec![
            TritPlane64::new(0x0000_FFFF, 0x0000_00FF), // 16 active
            TritPlane64::new(0x0000_FFFF, 0x0000_FF00), // 16 active
        ],
    )
    .unwrap();
    target.downstream_neighbors.push(downstream_handle);

    // Prune 24 out of 32 synapses (leaving 8 active -> 4x attenuation -> compensation shift = 2)
    let excise = TopologicalExcise::new(
        vec![0x0000_FFF0, 0x0000_0FFF],
        Some(downstream_handle),
    );
    let report = excise.apply(&mut target, &[&frozen_neighbor]).unwrap();

    assert_eq!(report.bits_excised, 24);
    assert_eq!(target.active_synapses(), 8);
    assert_eq!(report.energy_compensation_shift, 2); // 8 * 2^2 == 32
    assert_eq!(target.energy_compensation_shift, 2);

    // Ensure no hardware traps remain after clearing sign bits alongside nz
    assert!(!target.planes[0].has_trap());
    assert!(!target.planes[1].has_trap());

    let shunt = report.emitted_shunt.expect("shunt edge emitted");
    assert_eq!(shunt.downstream_hub, downstream_handle);
    assert_eq!(shunt.gain_shift, 2);
    assert_eq!(shunt.residual_active_ratio_pct, 25);

    // Frozen neighbor remains bit-identical
    assert_eq!(frozen_neighbor.digest(), frozen_digest);
}

#[test]
fn test_cow_arena_staging_from_surgeon_preserves_parent_epoch() {
    let vault = CoreIdentityVault::new(vec!["ZERO_FORGETTING".to_string()]);
    let genesis = GenesisRoot::mint(b"SURGEON_ARENA_TEST", &vault, 1_760_000_100);
    let dag = LineageDag::new(genesis, &vault).unwrap();
    let _proof0 = dag.verify_lineage(0, &vault).unwrap();

    let mut arena0 = EpochArena::new_anon(16).unwrap();
    let frozen_planes = vec![TritPlane64::new(0xFFFF_0000, 0x00FF_0000)];
    let target_planes = vec![TritPlane64::new(0x0000_00FF, 0x0000_000F)];

    let frozen_off = arena0.alloc_planes(&frozen_planes).unwrap();
    let target_off = arena0.alloc_planes(&target_planes).unwrap();

    let frozen_handle = HubHandle::from_typed(0, HubType::IdentityAnchor, frozen_off);
    let target_handle = HubHandle::from_typed(0, HubType::DenseTernary, target_off);

    let frozen_hub = CrystallizedHub::from_arena(frozen_handle, "frozen", &arena0, 1).unwrap();
    let mut target_hub = CrystallizedHub::from_arena(target_handle, "mutable", &arena0, 1).unwrap();

    // Stage surgery into forked CoW arena
    let mut arena1 = arena0.fork_cow().unwrap();
    let append = EpitaxialAppend::new(vec![TritPlane64::new(0x0000_FF00, 0x0000_F000)]);
    append.apply(&mut target_hub, &[&frozen_hub]).unwrap();
    target_hub.commit_to_cow_arena(&mut arena1).unwrap();

    // Parent Epoch 0 arena must remain untouched; Epoch 1 CoW arena has updated planes & intact frozen neighbor.
    assert_eq!(arena0.read_planes(target_off, 1).unwrap(), target_planes);
    assert_eq!(
        arena1.read_planes(target_off, 1).unwrap(),
        vec![TritPlane64::new(0x0000_FFFF, 0x0000_F00F)]
    );
    assert_eq!(
        planes_digest(&arena1.read_planes(frozen_off, 1).unwrap()),
        planes_digest(&frozen_planes)
    );
}
