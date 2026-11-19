#![forbid(unsafe_code)]

//! # vortex-surgeon
//!
//! Non-destructive crystal surgery on [`CrystallizedHub`] subgraphs:
//! - [`EpitaxialAppend`]: Additive-only growth into vacant (`base_nz == 0`) lanes.
//! - [`LaserAnnealPatch`]: Localized sparse `(flip_nz, flip_sign)` XOR annealing with boundary locks.
//! - [`TopologicalExcise`]: Safe pruning (`base_nz & (!kill_mask)`) with homeostatic energy compensation
//!   and downstream bypass shunt edges.

pub mod error;
pub mod hive;
pub mod hub;
pub mod ops;

pub use error::SurgeonError;
pub use hive::{
    EpitaxialHive, EpitaxialHiveBank, HIVE_BANK_SLOTS, HIVE_PLANES_PER_SLOT,
};
pub use hub::{planes_digest, BoundaryLock, CrystallizedHub, ShuntEdge};
pub use ops::{
    EpitaxialAppend, LaserAnnealPatch, LaserXorMask, SurgicalReport, TopologicalExcise,
};
