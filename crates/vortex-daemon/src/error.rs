use thiserror::Error;
use vortex_core::{CoreError, LineageError};
use vortex_foundry::FoundryError;
use vortex_gate::MutationException;
use vortex_sandbox_wasm::SandboxError;
use vortex_silicon_sim::SiliconSimError;
use vortex_surgeon::SurgeonError;

#[derive(Debug, Error)]
pub enum DaemonError {
    #[error("core error: {0}")]
    Core(CoreError),

    #[error("lineage verification error: {0}")]
    LineageVerificationError(#[from] LineageError),

    #[error("surgeon error: {0}")]
    Surgeon(#[from] SurgeonError),

    #[error("foundry error: {0}")]
    Foundry(#[from] FoundryError),

    #[error("gate rejected mutation: {0}")]
    Gate(#[from] MutationException),

    #[error("sandbox error: {0}")]
    Sandbox(#[from] SandboxError),

    #[error("silicon sim error: {0}")]
    SiliconSim(#[from] SiliconSimError),

    #[error("target hub '{0}' not found in active epoch")]
    TargetHubNotFound(String),

    #[error("snapshot serialization error: {0}")]
    SnapshotFormat(String),

    /// Evolutionary `/mission` tournament or hot-path promotion failure.
    #[error("mission / tournament error: {0}")]
    Mission(String),

    /// Native `.dylib` / cdylib compile or load failure for a hot-path champion.
    #[error("hot-path dylib error: {0}")]
    Dylib(String),

    #[error("daemon command channel closed")]
    ChannelClosed,
}

impl From<CoreError> for DaemonError {
    fn from(err: CoreError) -> Self {
        match err {
            CoreError::Lineage(le) => Self::LineageVerificationError(le),
            other => Self::Core(other),
        }
    }
}
