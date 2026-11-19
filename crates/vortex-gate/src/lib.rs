#![forbid(unsafe_code)]

//! # vortex-gate
//!
//! Compiler-Anchored Morphogenesis & Structural Safety Gate:
//! - [`hypergraph`]: `DistilledContradictionHypergraph` with 10 seed hyperedges and 5-step causal lookahead.
//! - [`mentor`]: Programmatic `rustc` Darwinian mentor wrapping `cargo check --message-format=json` and
//!   archiving failed mutations in the negative DPO log.
//! - [`pipeline`]: 10-Stage Filtration Pipeline (`TenStageGate`) enforcing safe-Rust, BLAKE3 lineage,
//!   DCH rollout, numerical parity (`< 1e-7`), and `Batch = 1` roofline improvement.

pub mod asm_inspector;
pub mod error;
pub mod hypergraph;
pub mod mentor;
pub mod mutator;
pub mod pipeline;
pub mod redteam;

pub use asm_inspector::{AsmInspector, AsmTelemetry};
pub use error::{MutationException, RustcDiagnostic};
pub use hypergraph::{
    CausalTransitionRule, ContradictionHyperedge, DistilledContradictionHypergraph,
    StateSignature,
};
pub use mentor::{parse_cargo_json_diagnostics, NegativeDpoRecord, RustcMentor};
pub use mutator::{
    compile_kernel_cdylib, recompile_champion_source, select_lowest_spill_artifact,
    CompiledDylibArtifact, KernelMutationKind, MutatedKernel, RustKernelMutator,
};
pub use pipeline::{
    GateApproval, KernelDispatchDecision, KernelDispatchPolicy, MutationProposal, StagePass,
    TenStageGate, TernaryKernel,
};
pub use redteam::{ChiralRedTeamGenerator, RedTeamProfile};
