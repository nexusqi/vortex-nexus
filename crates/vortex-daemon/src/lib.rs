#![forbid(unsafe_code)]

//! # vortex-daemon
//!
//! Always-on Tokio metabolic daemon for the Vortex Autopoietic Core:
//! - Accepts capability goals (`"Acquire Vision Patch Encoder"`, etc.)
//! - Runs background FWHT + Progressive STE crystallization (`vortex-foundry`)
//! - Evaluates the 10-Stage Filtration Pipeline + `rustc` JSON mentor (`vortex-gate`)
//! - Performs non-destructive CoW `EpitaxialAppend` (`vortex-surgeon`)
//! - Atomically switches the double-buffered RCU `HubDirectory` (`EpochA` <-> `EpochB`)

pub mod daemon;
pub mod error;
pub mod forager;
pub mod hive_runtime;
pub mod repl;
pub mod resonance;
pub mod skills;

pub use daemon::{
    spawn_daemon, AcquisitionReceipt, CapabilityGoal, DaemonCommand, MentorLoopReport,
    VortexDaemon,
};
pub use error::DaemonError;
pub use forager::ForageReport;
pub use repl::{execute_repl_command, run_interactive_repl, run_scripted_repl_demo};
pub use resonance::{
    DonorCrystalGraph, DonorKvCache, DonorLayer, DonorLayerKv, DonorProjection, DonorResidualSlice,
    DreamReport, EngineFootprint, MissionReport, ResonanceConfig, ResonanceLayerHandles,
    ResonanceReply, VortexResonanceEngine,
};
pub use vortex_core::{HotPathDispatchTable, HotPathImplKind, HotPathSlot};
pub use skills::{
    ActiveSkill, ActiveSkillRegistry, SynthesizeOptions,
};
