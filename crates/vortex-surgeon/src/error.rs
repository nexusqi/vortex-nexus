use thiserror::Error;
use vortex_core::CoreError;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SurgeonError {
    #[error("epitaxial bit collision at plane {plane_idx}: collision mask {collision_mask:#018x}")]
    EpitaxialCollision {
        plane_idx: usize,
        collision_mask: u64,
    },

    #[error("plane count mismatch: target has {target_planes} planes, patch has {patch_planes}")]
    PlaneCountMismatch {
        target_planes: usize,
        patch_planes: usize,
    },

    #[error("boundary activation lock violation on hub {hub_handle:#018x} ({reason})")]
    BoundaryLockViolation { hub_handle: u64, reason: String },

    #[error("surgical operation would leave target hub {hub_handle:#018x} frozen")]
    HubFrozen { hub_handle: u64 },

    #[error("operation introduced hardware trap (nz=0, sign=1) at plane {plane_idx}, mask {trap_mask:#018x}")]
    HardwareTrapIntroduced { plane_idx: usize, trap_mask: u64 },

    #[error("frozen neighbor hub {neighbor_handle:#018x} checksum mismatch")]
    NeighborIntegrityViolation { neighbor_handle: u64 },

    #[error("downstream hub {downstream_handle:#018x} required for shunt bypass was not provided")]
    MissingDownstreamTarget { downstream_handle: u64 },

    #[error("core runtime error: {0}")]
    Core(String),
}

impl From<CoreError> for SurgeonError {
    fn from(err: CoreError) -> Self {
        Self::Core(err.to_string())
    }
}
