use serde::{Deserialize, Serialize};
use vortex_core::{HubHandle, TritPlane64};

use crate::error::SurgeonError;
use crate::hub::{BoundaryLock, CrystallizedHub, ShuntEdge};

/// Outcome metadata returned after a successful crystal surgery operation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SurgicalReport {
    pub target_hub: HubHandle,
    pub planes_touched: usize,
    pub bits_added: u32,
    pub bits_flipped: u32,
    pub bits_excised: u32,
    pub energy_compensation_shift: i8,
    pub emitted_shunt: Option<ShuntEdge>,
}

/// Non-destructive additive surgery: writes new ternary connections *only* where `base_nz == 0`.
///
/// Any bit collision (`base_nz & add_nz != 0`) aborts atomically with [`SurgeonError::EpitaxialCollision`],
/// guaranteeing `0.0%` catastrophic forgetting on pre-existing paths.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EpitaxialAppend {
    pub additions: Vec<TritPlane64>,
}

impl EpitaxialAppend {
    pub fn new(additions: Vec<TritPlane64>) -> Self {
        Self { additions }
    }

    pub fn apply(
        &self,
        target: &mut CrystallizedHub,
        frozen_neighbors: &[&CrystallizedHub],
    ) -> Result<SurgicalReport, SurgeonError> {
        if target.frozen {
            return Err(SurgeonError::HubFrozen {
                hub_handle: target.handle.as_u64(),
            });
        }
        if target.planes.len() != self.additions.len() {
            return Err(SurgeonError::PlaneCountMismatch {
                target_planes: target.planes.len(),
                patch_planes: self.additions.len(),
            });
        }

        // Snapshot frozen neighbor digests to guarantee zero side-effect corruption.
        let neighbor_digests: Vec<(HubHandle, [u8; 32])> = frozen_neighbors
            .iter()
            .map(|h| (h.handle, h.digest()))
            .collect();

        // Phase 1: Full pre-flight validation (atomic: no partial writes on error).
        let mut staged = Vec::with_capacity(target.planes.len());
        let mut planes_touched = 0usize;
        let mut bits_added = 0u32;

        for (idx, (base, add)) in target.planes.iter().zip(self.additions.iter()).enumerate() {
            let add_trap = add.trap_mask();
            if add_trap != 0 {
                return Err(SurgeonError::HardwareTrapIntroduced {
                    plane_idx: idx,
                    trap_mask: add_trap,
                });
            }

            let collision = base.nz & add.nz;
            if collision != 0 {
                return Err(SurgeonError::EpitaxialCollision {
                    plane_idx: idx,
                    collision_mask: collision,
                });
            }

            // Write ONLY into slots where base_nz == 0; existing active bits & signs are untouched.
            let new_nz = base.nz | add.nz;
            let new_sign = (base.sign & base.nz) | (add.sign & add.nz);
            let merged = TritPlane64::checked_new(new_nz, new_sign).map_err(|_| {
                SurgeonError::HardwareTrapIntroduced {
                    plane_idx: idx,
                    trap_mask: (!new_nz) & new_sign,
                }
            })?;

            if add.nz != 0 {
                planes_touched += 1;
                bits_added += add.nz.count_ones();
            }
            staged.push(merged);
        }

        // Phase 2: Commit staged planes atomically.
        target.planes = staged;

        verify_neighbor_integrity(frozen_neighbors, &neighbor_digests)?;

        Ok(SurgicalReport {
            target_hub: target.handle,
            planes_touched,
            bits_added,
            bits_flipped: 0,
            bits_excised: 0,
            energy_compensation_shift: target.energy_compensation_shift,
            emitted_shunt: None,
        })
    }
}

/// Sparse per-plane XOR patch for localized laser annealing.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct LaserXorMask {
    pub flip_nz: u64,
    pub flip_sign: u64,
}

/// Applies localized sparse `(flip_nz, flip_sign)` XOR masks while enforcing boundary
/// activation locks on neighboring hubs.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LaserAnnealPatch {
    pub masks: Vec<LaserXorMask>,
    pub boundary_locks: Vec<BoundaryLock>,
}

impl LaserAnnealPatch {
    pub fn new(masks: Vec<LaserXorMask>, boundary_locks: Vec<BoundaryLock>) -> Self {
        Self {
            masks,
            boundary_locks,
        }
    }

    pub fn apply(
        &self,
        target: &mut CrystallizedHub,
        neighbors: &[&CrystallizedHub],
    ) -> Result<SurgicalReport, SurgeonError> {
        if target.frozen {
            return Err(SurgeonError::HubFrozen {
                hub_handle: target.handle.as_u64(),
            });
        }
        if target.planes.len() != self.masks.len() {
            return Err(SurgeonError::PlaneCountMismatch {
                target_planes: target.planes.len(),
                patch_planes: self.masks.len(),
            });
        }

        // Verify all boundary locks and neighbor integrity before modifying any bits.
        for lock in &self.boundary_locks {
            if lock.protected_lane_masks.len() != self.masks.len() {
                return Err(SurgeonError::PlaneCountMismatch {
                    target_planes: self.masks.len(),
                    patch_planes: lock.protected_lane_masks.len(),
                });
            }
            let neighbor = neighbors
                .iter()
                .find(|n| n.handle == lock.locked_hub)
                .ok_or_else(|| SurgeonError::BoundaryLockViolation {
                    hub_handle: lock.locked_hub.as_u64(),
                    reason: "locked neighbor hub missing from context".to_string(),
                })?;

            if neighbor.digest() != lock.expected_neighbor_digest {
                return Err(SurgeonError::NeighborIntegrityViolation {
                    neighbor_handle: neighbor.handle.as_u64(),
                });
            }

            for (plane_idx, (&mask, &protected)) in self
                .masks
                .iter()
                .zip(lock.protected_lane_masks.iter())
                .enumerate()
            {
                let touch = (mask.flip_nz | mask.flip_sign) & protected;
                if touch != 0 {
                    return Err(SurgeonError::BoundaryLockViolation {
                        hub_handle: lock.locked_hub.as_u64(),
                        reason: format!(
                            "XOR mask collides with protected boundary lanes at plane {plane_idx} (mask {touch:#018x})"
                        ),
                    });
                }
            }
        }

        let neighbor_digests: Vec<(HubHandle, [u8; 32])> =
            neighbors.iter().map(|h| (h.handle, h.digest())).collect();

        // Pre-flight compute all XOR transitions and check hardware trap invariant.
        let mut staged = Vec::with_capacity(target.planes.len());
        let mut planes_touched = 0usize;
        let mut bits_flipped = 0u32;

        for (idx, (base, mask)) in target.planes.iter().zip(self.masks.iter()).enumerate() {
            let new_nz = base.nz ^ mask.flip_nz;
            // Clear sign bit automatically if nz became 0? Only if mask explicitly clears it,
            // otherwise enforce hardware trap check strictly so malformed XOR patches are caught.
            let new_sign = base.sign ^ mask.flip_sign;
            let patched = TritPlane64::checked_new(new_nz, new_sign).map_err(|_| {
                SurgeonError::HardwareTrapIntroduced {
                    plane_idx: idx,
                    trap_mask: (!new_nz) & new_sign,
                }
            })?;

            let changed_lanes = mask.flip_nz | mask.flip_sign;
            if changed_lanes != 0 {
                planes_touched += 1;
                bits_flipped += changed_lanes.count_ones();
            }
            staged.push(patched);
        }

        target.planes = staged;

        verify_neighbor_integrity(neighbors, &neighbor_digests)?;

        Ok(SurgicalReport {
            target_hub: target.handle,
            planes_touched,
            bits_added: 0,
            bits_flipped,
            bits_excised: 0,
            energy_compensation_shift: target.energy_compensation_shift,
            emitted_shunt: None,
        })
    }
}

/// Clears targeted bits via `base_nz & (!kill_mask)` and computes a homeostatic
/// `energy_compensation_shift: i8` (plus optional bypass [`ShuntEdge`]) so downstream hubs
/// do not suffer activation collapse.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TopologicalExcise {
    pub kill_masks: Vec<u64>,
    pub downstream_shunt_target: Option<HubHandle>,
}

impl TopologicalExcise {
    pub fn new(kill_masks: Vec<u64>, downstream_shunt_target: Option<HubHandle>) -> Self {
        Self {
            kill_masks,
            downstream_shunt_target,
        }
    }

    pub fn apply(
        &self,
        target: &mut CrystallizedHub,
        frozen_neighbors: &[&CrystallizedHub],
    ) -> Result<SurgicalReport, SurgeonError> {
        if target.frozen {
            return Err(SurgeonError::HubFrozen {
                hub_handle: target.handle.as_u64(),
            });
        }
        if target.planes.len() != self.kill_masks.len() {
            return Err(SurgeonError::PlaneCountMismatch {
                target_planes: target.planes.len(),
                patch_planes: self.kill_masks.len(),
            });
        }
        if let Some(downstream) = self.downstream_shunt_target {
            if !target.downstream_neighbors.is_empty()
                && !target.downstream_neighbors.contains(&downstream)
            {
                return Err(SurgeonError::MissingDownstreamTarget {
                    downstream_handle: downstream.as_u64(),
                });
            }
        }

        let neighbor_digests: Vec<(HubHandle, [u8; 32])> = frozen_neighbors
            .iter()
            .map(|h| (h.handle, h.digest()))
            .collect();

        let pre_active = target.active_synapses();
        let mut staged = Vec::with_capacity(target.planes.len());
        let mut planes_touched = 0usize;
        let mut bits_excised = 0u32;

        for (idx, (base, &kill_mask)) in target.planes.iter().zip(self.kill_masks.iter()).enumerate()
        {
            let cleared_bits = base.nz & kill_mask;
            let new_nz = base.nz & (!kill_mask);
            // Keep sign = 0 wherever nz becomes 0 to preserve the hardware trap invariant.
            let new_sign = base.sign & new_nz;
            let excised = TritPlane64::checked_new(new_nz, new_sign).map_err(|_| {
                SurgeonError::HardwareTrapIntroduced {
                    plane_idx: idx,
                    trap_mask: (!new_nz) & new_sign,
                }
            })?;

            if cleared_bits != 0 {
                planes_touched += 1;
                bits_excised += cleared_bits.count_ones();
            }
            staged.push(excised);
        }

        target.planes = staged;
        let post_active = target.active_synapses();

        // Compute homeostatic energy compensation shift (in log2 attenuation buckets, clamped to i8)
        // so downstream activation variance remains conserved: E_post * 2^shift ~= E_pre.
        let shift = compute_homeostatic_shift(pre_active, post_active);
        target.energy_compensation_shift = shift;

        let emitted_shunt = self.downstream_shunt_target.map(|downstream_hub| {
            let ratio_pct = if pre_active == 0 {
                100
            } else {
                ((post_active * 100) / pre_active).min(100) as u8
            };
            let edge = ShuntEdge {
                source_hub: target.handle,
                downstream_hub,
                gain_shift: shift,
                residual_active_ratio_pct: ratio_pct,
            };
            target.shunt_edges.push(edge.clone());
            edge
        });

        verify_neighbor_integrity(frozen_neighbors, &neighbor_digests)?;

        Ok(SurgicalReport {
            target_hub: target.handle,
            planes_touched,
            bits_added: 0,
            bits_flipped: 0,
            bits_excised,
            energy_compensation_shift: shift,
            emitted_shunt,
        })
    }
}

/// Computes `round(log2(pre / post))` clamped to `[0, 15]` (or `16` on complete excision)
/// to compensate downstream gain after topological pruning.
fn compute_homeostatic_shift(pre_active: u32, post_active: u32) -> i8 {
    if pre_active == 0 || post_active >= pre_active {
        return 0;
    }
    if post_active == 0 {
        // Total collapse on direct pathway -> signal full shunt bypass gain.
        return 16;
    }
    // Find smallest shift s >= 0 such that post_active * 2^s approximates pre_active.
    let mut best_shift = 0i8;
    let mut best_err = pre_active.abs_diff(post_active);
    for s in 1..=15i8 {
        let scaled = post_active.saturating_mul(1u32 << (s as u32));
        let err = pre_active.abs_diff(scaled);
        if err < best_err {
            best_err = err;
            best_shift = s;
        }
    }
    best_shift
}

fn verify_neighbor_integrity(
    neighbors: &[&CrystallizedHub],
    expected: &[(HubHandle, [u8; 32])],
) -> Result<(), SurgeonError> {
    for (hub, (expected_handle, expected_digest)) in neighbors.iter().zip(expected.iter()) {
        debug_assert_eq!(hub.handle, *expected_handle);
        if hub.digest() != *expected_digest {
            return Err(SurgeonError::NeighborIntegrityViolation {
                neighbor_handle: hub.handle.as_u64(),
            });
        }
    }
    Ok(())
}
