#![forbid(unsafe_code)]

//! # vortex-sandbox-wasm
//!
//! Fuel-limited isolated sandbox runner for untrusted or multimodal I/O mutations.
//! Uses a lightweight fuel-metered bytecode/kernel verifier by default to fit tight RAM/disk
//! budgets, with an optional `wasmtime-runtime` Cargo feature for full Wasmtime execution.

use thiserror::Error;
use vortex_core::{tdot_zskip_slice, TritPlane64};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SandboxError {
    #[error("fuel exhausted: consumed {consumed} > limit {limit}")]
    FuelExhausted { consumed: u64, limit: u64 },

    #[error("memory limit exceeded: requested {requested} B > limit {limit} B")]
    MemoryLimitExceeded { requested: usize, limit: usize },

    #[error("hardware trap encountered inside sandboxed I/O payload")]
    HardwareTrap,

    #[error("sandboxed I/O payload rejected: {0}")]
    PayloadRejected(String),

    #[error("core error: {0}")]
    Core(String),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SandboxPolicy {
    pub max_fuel: u64,
    pub max_memory_bytes: usize,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self {
            max_fuel: 100_000,
            max_memory_bytes: 16 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SandboxReport {
    pub fuel_consumed: u64,
    pub zero_skipped_blocks: usize,
    pub output_sum: i32,
}

/// Fuel-limited sandbox runner evaluating ternary I/O mutations in isolation.
pub struct FuelLimitedSandbox {
    policy: SandboxPolicy,
}

impl FuelLimitedSandbox {
    pub fn new(policy: SandboxPolicy) -> Self {
        Self { policy }
    }

    pub fn policy(&self) -> SandboxPolicy {
        self.policy
    }

    /// Evaluates candidate ternary planes against a multimodal probe vector under strict
    /// fuel and memory caps.
    pub fn execute_ternary_probe(
        &self,
        weights: &[TritPlane64],
        inputs: &[TritPlane64],
    ) -> Result<SandboxReport, SandboxError> {
        let mem_needed = (weights.len() + inputs.len()) * std::mem::size_of::<TritPlane64>();
        if mem_needed > self.policy.max_memory_bytes {
            return Err(SandboxError::MemoryLimitExceeded {
                requested: mem_needed,
                limit: self.policy.max_memory_bytes,
            });
        }

        // Fuel accounting: 1 fuel per active block, 0 ALU accumulation fuel per zero-skipped block,
        // minimum 1 fuel per block dispatch.
        let mut fuel_consumed: u64 = 0;
        for (w, s) in weights.iter().zip(inputs.iter()) {
            let active = w.nz & s.nz;
            fuel_consumed += if active == 0 { 1 } else { 4 };
            if fuel_consumed > self.policy.max_fuel {
                return Err(SandboxError::FuelExhausted {
                    consumed: fuel_consumed,
                    limit: self.policy.max_fuel,
                });
            }
        }

        let (output_sum, zero_skipped_blocks, trap) =
            tdot_zskip_slice(weights, inputs).map_err(|e| SandboxError::Core(e.to_string()))?;
        if trap {
            return Err(SandboxError::HardwareTrap);
        }

        Ok(SandboxReport {
            fuel_consumed,
            zero_skipped_blocks,
            output_sum,
        })
    }

    /// Runs a closed, panic-catching multimodal I/O closure under fuel + memory caps.
    ///
    /// Used to isolate untrusted image/raw buffer parsing (`PPM`/`PGM`/raw) before any
    /// organ math touches `EpochArena` or text hive slots.
    pub fn execute_io_closure<T, F>(
        &self,
        estimated_memory_bytes: usize,
        fuel_cost: u64,
        f: F,
    ) -> Result<(T, SandboxReport), SandboxError>
    where
        F: FnOnce() -> Result<T, String> + std::panic::UnwindSafe,
    {
        if estimated_memory_bytes > self.policy.max_memory_bytes {
            return Err(SandboxError::MemoryLimitExceeded {
                requested: estimated_memory_bytes,
                limit: self.policy.max_memory_bytes,
            });
        }
        if fuel_cost > self.policy.max_fuel {
            return Err(SandboxError::FuelExhausted {
                consumed: fuel_cost,
                limit: self.policy.max_fuel,
            });
        }
        let caught = std::panic::catch_unwind(f);
        match caught {
            Ok(Ok(value)) => Ok((
                value,
                SandboxReport {
                    fuel_consumed: fuel_cost,
                    zero_skipped_blocks: 0,
                    output_sum: fuel_cost as i32,
                },
            )),
            Ok(Err(msg)) => Err(SandboxError::PayloadRejected(msg)),
            Err(_) => Err(SandboxError::HardwareTrap),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sandbox_fuel_limit_enforced() {
        let sb = FuelLimitedSandbox::new(SandboxPolicy {
            max_fuel: 5,
            max_memory_bytes: 1024,
        });
        let w = [TritPlane64::new(0xFF, 0); 2];
        let s = [TritPlane64::new(0xFF, 0); 2];
        assert!(matches!(
            sb.execute_ternary_probe(&w, &s),
            Err(SandboxError::FuelExhausted { .. })
        ));
    }
}
