//! # vortex-silicon-sim
//!
//! Cycle-accurate behavioral RTL model (and Verilator FFI bridge when `verilator-ffi` is enabled)
//! for verifying `TDOT.ZSKIP` ALU pipelines and `AsyncRouter` flit routing.

use thiserror::Error;
use vortex_core::{tdot_zskip_64, HubHandle, TritPlane64};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SiliconSimError {
    #[error("hardware trap asserted on cycle {cycle}")]
    TrapAsserted { cycle: u64 },

    #[error("length mismatch between weight and state buses")]
    BusWidthMismatch,
}

/// Cycle-accurate telemetry emitted by the TDOT.ZSKIP RTL harness.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RtlCycleStats {
    pub cycles_elapsed: u64,
    pub zero_skip_cycles_saved: u64,
    pub accumulator: i32,
}

/// Cycle-accurate behavioral model of the dual-rail TDOT.ZSKIP MAC unit + Async Router.
pub struct TdotSiliconHarness {
    cycles: u64,
    zero_skips: u64,
}

impl Default for TdotSiliconHarness {
    fn default() -> Self {
        Self::new()
    }
}

impl TdotSiliconHarness {
    pub fn new() -> Self {
        Self {
            cycles: 0,
            zero_skips: 0,
        }
    }

    /// Simulates cycle-by-cycle `TDOT.ZSKIP` execution across `weights` and `states`.
    /// Active blocks consume 1 ALU cycle; zero-skipped blocks consume 0 ALU accumulation cycles.
    pub fn step_tdot_pipeline(
        &mut self,
        weights: &[TritPlane64],
        states: &[TritPlane64],
    ) -> Result<RtlCycleStats, SiliconSimError> {
        if weights.len() != states.len() {
            return Err(SiliconSimError::BusWidthMismatch);
        }

        let mut acc: i32 = 0;
        for (w, s) in weights.iter().zip(states.iter()) {
            let (dot, skipped, w_trap) = tdot_zskip_64(w.nz, w.sign, s.nz, s.sign);
            if w_trap || s.has_trap() {
                return Err(SiliconSimError::TrapAsserted { cycle: self.cycles });
            }
            if skipped {
                self.zero_skips += 1;
            } else {
                self.cycles += 1;
                acc += dot as i32;
            }
        }

        Ok(RtlCycleStats {
            cycles_elapsed: self.cycles,
            zero_skip_cycles_saved: self.zero_skips,
            accumulator: acc,
        })
    }

    /// Simulates an asynchronous flit hop to a destination `HubHandle`.
    #[inline]
    pub fn route_async_flit(&mut self, target: HubHandle) -> u16 {
        self.cycles += 1;
        target.epoch_id()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vortex_core::HubType;

    #[test]
    fn test_silicon_sim_tdot_zskip_and_async_router() {
        let mut sim = TdotSiliconHarness::new();
        let w = [
            TritPlane64::new(0x00FF, 0x0000),
            TritPlane64::new(0x00FF, 0x0000),
        ];
        let s = [
            TritPlane64::new(0x00FF, 0x000F),
            TritPlane64::new(0xFF00, 0x0000), // disjoint -> zero-skipped!
        ];
        let stats = sim.step_tdot_pipeline(&w, &s).unwrap();
        assert_eq!(stats.cycles_elapsed, 1);
        assert_eq!(stats.zero_skip_cycles_saved, 1);
        assert_eq!(stats.accumulator, 0);

        let dest = HubHandle::from_typed(7, HubType::VisionPatchEncoder, 0x100);
        assert_eq!(sim.route_async_flit(dest), 7);
    }
}
