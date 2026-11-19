use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Structured mutation rejection emitted by the 10-stage filtration pipeline or DCH rollout.
#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MutationException {
    #[error(
        "hypergraph contradiction at lookahead step {step_ahead}: edge #{edge_id} ({reason}), state={state_bits:#018x}, mask={forbidden_mask:#018x}"
    )]
    HypergraphContradiction {
        step_ahead: u8,
        edge_id: u32,
        reason: String,
        state_bits: u64,
        forbidden_mask: u64,
    },

    #[error("rustc mentor rejected candidate crate with {error_count} compiler errors")]
    RustcCheckFailed {
        error_count: usize,
        diagnostics: Vec<RustcDiagnostic>,
    },

    #[error("unsafe code detected in candidate module '{module_name}'")]
    ForbiddenUnsafeCode { module_name: String },

    #[error("lineage or CoreIdentityVault verification failed: {0}")]
    LineageViolation(String),

    #[error("numerical parity failed: max_abs_diff={max_abs_diff_micro}e-6, golden_drop_bps={accuracy_drop_bps}")]
    ParityFailure {
        max_abs_diff_micro: u64,
        accuracy_drop_bps: u32,
    },

    #[error("batch=1 roofline regression: baseline={baseline_ns}ns, candidate={candidate_ns}ns")]
    RooflineRegression {
        baseline_ns: u64,
        candidate_ns: u64,
    },

    #[error("stage {stage} ({name}) failed: {detail}")]
    StageRejected {
        stage: u8,
        name: String,
        detail: String,
    },
}

/// Parsed diagnostic item from `cargo check --message-format=json`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RustcDiagnostic {
    pub level: String,
    pub code: Option<String>,
    pub message: String,
    pub file: Option<String>,
    pub line_start: Option<u32>,
    pub column_start: Option<u32>,
    pub rendered: Option<String>,
}
