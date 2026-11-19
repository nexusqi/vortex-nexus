use serde::{Deserialize, Serialize};
use vortex_core::{EpochArena, HubHandle, TritPlane64};

use crate::error::SurgeonError;

/// Read-only cryptographic digest of a hub's bitplanes used to prove zero bit-corruption
/// across frozen neighboring hubs.
pub fn planes_digest(planes: &[TritPlane64]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"VORTEX_HUB_DIGEST_V1");
    hasher.update(&(planes.len() as u64).to_le_bytes());
    for p in planes {
        hasher.update(&p.nz.to_le_bytes());
        hasher.update(&p.sign.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Bypass shunt edge emitted by [`crate::TopologicalExcise`] when excised pathways
/// require downstream routing compensation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ShuntEdge {
    pub source_hub: HubHandle,
    pub downstream_hub: HubHandle,
    pub gain_shift: i8,
    pub residual_active_ratio_pct: u8,
}

/// Boundary activation lock protecting neighboring hubs and specific bitlanes during laser annealing.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BoundaryLock {
    pub locked_hub: HubHandle,
    /// Per-plane mask of boundary lanes coupled to `locked_hub` that must not be mutated.
    pub protected_lane_masks: Vec<u64>,
    /// Expected immutable digest of the neighbor hub prior to and after surgery.
    pub expected_neighbor_digest: [u8; 32],
}

/// Crystallized ternary subgraph stored in safe Rust prior to/during CoW arena staging.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CrystallizedHub {
    pub handle: HubHandle,
    pub label: String,
    pub planes: Vec<TritPlane64>,
    pub frozen: bool,
    pub energy_compensation_shift: i8,
    pub shunt_edges: Vec<ShuntEdge>,
    pub downstream_neighbors: Vec<HubHandle>,
}

impl CrystallizedHub {
    pub fn new(
        handle: HubHandle,
        label: impl Into<String>,
        planes: Vec<TritPlane64>,
    ) -> Result<Self, SurgeonError> {
        for (idx, p) in planes.iter().enumerate() {
            let trap = p.trap_mask();
            if trap != 0 {
                return Err(SurgeonError::HardwareTrapIntroduced {
                    plane_idx: idx,
                    trap_mask: trap,
                });
            }
        }
        Ok(Self {
            handle,
            label: label.into(),
            planes,
            frozen: false,
            energy_compensation_shift: 0,
            shunt_edges: Vec::new(),
            downstream_neighbors: Vec::new(),
        })
    }

    pub fn from_arena(
        handle: HubHandle,
        label: impl Into<String>,
        arena: &EpochArena,
        plane_count: usize,
    ) -> Result<Self, SurgeonError> {
        let planes = arena.read_planes(handle.arena_offset(), plane_count)?;
        Self::new(handle, label, planes)
    }

    /// Writes updated planes into a Copy-on-Write forked arena at this hub's offset.
    pub fn commit_to_cow_arena(&self, arena: &mut EpochArena) -> Result<(), SurgeonError> {
        arena.write_planes_at(self.handle.arena_offset(), &self.planes)?;
        Ok(())
    }

    #[inline]
    pub fn digest(&self) -> [u8; 32] {
        planes_digest(&self.planes)
    }

    #[inline]
    pub fn active_synapses(&self) -> u32 {
        self.planes.iter().map(TritPlane64::active_count).sum()
    }

    /// Net signed weight sum (`#pos - #neg`) used as a proxy for hub activation energy.
    pub fn net_weight_balance(&self) -> i32 {
        let mut balance = 0i32;
        for p in &self.planes {
            let pos = (p.nz & (!p.sign)).count_ones() as i32;
            let neg = (p.nz & p.sign).count_ones() as i32;
            balance += pos - neg;
        }
        balance
    }
}
