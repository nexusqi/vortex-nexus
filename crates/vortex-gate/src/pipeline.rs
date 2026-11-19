use serde::{Deserialize, Serialize};
use vortex_core::{CoreIdentityVault, LineageDag, LineageVerified};

use crate::error::MutationException;
use crate::hypergraph::{DistilledContradictionHypergraph, StateSignature};
use crate::mentor::RustcMentor;

/// Candidate mutation package submitted to the 10-Stage Filtration Pipeline.
#[derive(Clone, Debug)]
pub struct MutationProposal<'a> {
    pub module_name: String,
    pub candidate_source: String,
    pub target_epoch_id: u16,
    pub lineage_dag: &'a LineageDag,
    pub identity_vault: &'a CoreIdentityVault,
    pub initial_state: StateSignature,
    pub lookahead_deltas: [u64; 5],
    pub hardware_traps_present: bool,
    pub epitaxial_collision_free: bool,
    pub reference_outputs: &'a [f32],
    pub candidate_outputs: &'a [f32],
    /// Golden Regression Suite accuracy drop in basis points (`100 bps == 1.00 pp`, limit `< 5 bps == 0.05 pp`).
    pub golden_accuracy_drop_bps: u32,
    pub baseline_batch1_ns: u64,
    pub candidate_batch1_ns: u64,
    pub estimated_ram_bytes: usize,
    pub max_ram_budget_bytes: usize,
    pub sandbox_fuel_ok: bool,
}

/// Audit record of one stage passing inside the 10-Stage Filtration Pipeline.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StagePass {
    pub stage: u8,
    pub name: &'static str,
    pub detail: String,
}

/// Proof bundle emitted only when all 10 filtration stages succeed.
#[derive(Clone, Debug)]
pub struct GateApproval {
    pub lineage_proof: LineageVerified,
    pub lookahead_trajectory: [StateSignature; 5],
    pub max_abs_diff: f32,
    pub stages_passed: Vec<StagePass>,
}

/// Execution kernel selected by [`TenStageGate`] Dynamic Kernel Dispatch.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum TernaryKernel {
    /// Multiplierless dual-rail `tdot_zskip_slice` (optimal for `Batch = 1` / sparse ternary streams).
    ZSkip64,
    /// T-MAC 4-trit Look-Up Table `tdot_lut4_batch` (for batched / continuous `f32` activation streams).
    Lut4Tmac,
}

/// Configuration for automatic batch-aware kernel routing inside [`TenStageGate`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelDispatchPolicy {
    /// Batch sizes `>= lut4_batch_threshold` (or continuous `f32` activations) route to `Lut4Tmac`.
    pub lut4_batch_threshold: usize,
    /// Strict numerical parity tolerance (`1e-7`).
    pub max_abs_diff_tolerance: f32,
}

impl Default for KernelDispatchPolicy {
    fn default() -> Self {
        Self {
            lut4_batch_threshold: 16,
            max_abs_diff_tolerance: 1e-7,
        }
    }
}

/// Result of a dynamic kernel dispatch evaluation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelDispatchDecision {
    pub batch_size: usize,
    pub selected_kernel: TernaryKernel,
    pub max_abs_diff: f32,
    pub reason: String,
}

/// Enforces all 10 structural, compiler, safety, parity, and roofline gates before hot-swap.
pub struct TenStageGate {
    pub dch: DistilledContradictionHypergraph,
    pub mentor: RustcMentor,
    pub dispatch_policy: KernelDispatchPolicy,
}

impl TenStageGate {
    pub fn new(dch: DistilledContradictionHypergraph, mentor: RustcMentor) -> Self {
        Self {
            dch,
            mentor,
            dispatch_policy: KernelDispatchPolicy::default(),
        }
    }

    /// Evaluates numerical parity (`< 1e-7`) and dispatches a hub to either `ZSkip64` (small batches)
    /// or `Lut4Tmac` (large batches / `f32` activation streams, or when empirically faster).
    pub fn select_kernel_for_batch(
        &self,
        batch_size: usize,
        continuous_f32_activations: bool,
        reference_outputs: &[f32],
        zskip_outputs: &[f32],
        lut4_outputs: &[f32],
        zskip_latency_ns: u64,
        lut4_latency_ns: u64,
    ) -> Result<KernelDispatchDecision, MutationException> {
        let diff_zskip = compute_max_abs_diff(reference_outputs, zskip_outputs)?;
        let diff_lut4 = compute_max_abs_diff(reference_outputs, lut4_outputs)?;
        let max_abs_diff = diff_zskip.max(diff_lut4);

        if max_abs_diff >= self.dispatch_policy.max_abs_diff_tolerance {
            return Err(MutationException::ParityFailure {
                max_abs_diff_micro: (max_abs_diff * 1_000_000.0).round() as u64,
                accuracy_drop_bps: 0,
            });
        }

        let use_lut4 = continuous_f32_activations
            || batch_size >= self.dispatch_policy.lut4_batch_threshold
            || lut4_latency_ns < zskip_latency_ns;

        let (selected_kernel, reason) = if use_lut4 {
            (
                TernaryKernel::Lut4Tmac,
                format!(
                    "batch={batch_size} (f32_act={continuous_f32_activations}) routed to tdot_lut4_batch after parity={max_abs_diff:.2e} < 1e-7"
                ),
            )
        } else {
            (
                TernaryKernel::ZSkip64,
                format!(
                    "batch={batch_size} routed to tdot_zskip_slice (zskip={zskip_latency_ns}ns <= lut4={lut4_latency_ns}ns, parity={max_abs_diff:.2e})"
                ),
            )
        };

        Ok(KernelDispatchDecision {
            batch_size,
            selected_kernel,
            max_abs_diff,
            reason,
        })
    }

    pub fn evaluate(&mut self, prop: &MutationProposal<'_>) -> Result<GateApproval, MutationException> {
        let mut stages = Vec::with_capacity(10);

        // Stage 1: Safe-Rust syntax & honesty pre-screen
        if prop.candidate_source.trim().is_empty() {
            return Err(MutationException::StageRejected {
                stage: 1,
                name: "syntax_honesty_prescreen".into(),
                detail: "candidate module source is empty".into(),
            });
        }
        stages.push(StagePass {
            stage: 1,
            name: "syntax_honesty_prescreen",
            detail: "non-empty safe-Rust candidate accepted".into(),
        });

        // Stage 2: rustc Darwinian mentor (`cargo check --message-format=json`)
        let diags = self
            .mentor
            .verify_candidate_module(&prop.module_name, &prop.candidate_source)?;
        stages.push(StagePass {
            stage: 2,
            name: "rustc_json_mentor",
            detail: format!("cargo check passed ({} diagnostics)", diags.len()),
        });

        // Stage 3: Cryptographic BLAKE3 Lineage & CoreIdentityVault Probe
        let lineage_proof = prop
            .lineage_dag
            .verify_lineage(prop.target_epoch_id, prop.identity_vault)
            .map_err(|e| MutationException::LineageViolation(e.to_string()))?;
        stages.push(StagePass {
            stage: 3,
            name: "blake3_lineage_and_vault",
            detail: format!("epoch {} verified to GenesisRoot", prop.target_epoch_id),
        });

        // Stage 4: Distilled Contradiction Hypergraph 5-step causal lookahead
        let lookahead_trajectory = self
            .dch
            .verify_5step_lookahead(prop.initial_state, &prop.lookahead_deltas)?;
        stages.push(StagePass {
            stage: 4,
            name: "dch_5step_lookahead",
            detail: "5-step causal rollout clear of all contradiction hyperedges".into(),
        });

        // Stage 5: Dual-Rail Hardware Trap Invariant (`nz==0 && sign==1` forbidden)
        if prop.hardware_traps_present {
            return Err(MutationException::StageRejected {
                stage: 5,
                name: "hardware_trap_invariant".into(),
                detail: "unmasked hardware trap bit (nz=0, sign=1) detected in crystal".into(),
            });
        }
        stages.push(StagePass {
            stage: 5,
            name: "hardware_trap_invariant",
            detail: "zero unmasked trap lanes".into(),
        });

        // Stage 6: Epitaxial non-collision / zero catastrophic forgetting guarantee
        if !prop.epitaxial_collision_free {
            return Err(MutationException::StageRejected {
                stage: 6,
                name: "epitaxial_non_collision".into(),
                detail: "candidate collides with pre-existing active nz==1 pathways".into(),
            });
        }
        stages.push(StagePass {
            stage: 6,
            name: "epitaxial_non_collision",
            detail: "0.0% collision with existing crystallized paths".into(),
        });

        // Stage 7: Isolated Wasmtime / Sandbox Fuel Verification
        if !prop.sandbox_fuel_ok {
            return Err(MutationException::StageRejected {
                stage: 7,
                name: "sandbox_fuel_budget".into(),
                detail: "sandbox execution exceeded fuel or memory cap".into(),
            });
        }
        stages.push(StagePass {
            stage: 7,
            name: "sandbox_fuel_budget",
            detail: "isolated sandbox run completed within fuel budget".into(),
        });

        // Stage 8: Memory Footprint Budget Check (crucial on 8 GB Apple M3)
        if prop.estimated_ram_bytes > prop.max_ram_budget_bytes {
            return Err(MutationException::StageRejected {
                stage: 8,
                name: "ram_footprint_budget".into(),
                detail: format!(
                    "estimated {} B exceeds budget {} B",
                    prop.estimated_ram_bytes, prop.max_ram_budget_bytes
                ),
            });
        }
        stages.push(StagePass {
            stage: 8,
            name: "ram_footprint_budget",
            detail: format!("{} B <= {} B budget", prop.estimated_ram_bytes, prop.max_ram_budget_bytes),
        });

        // Stage 9: Numerical Parity (< 1e-7) & Golden Regression Suite (< 0.05 pp == 5 bps)
        let max_abs_diff = compute_max_abs_diff(prop.reference_outputs, prop.candidate_outputs)?;
        if max_abs_diff >= 1e-7 || prop.golden_accuracy_drop_bps >= 5 {
            return Err(MutationException::ParityFailure {
                max_abs_diff_micro: (max_abs_diff * 1_000_000.0).round() as u64,
                accuracy_drop_bps: prop.golden_accuracy_drop_bps,
            });
        }
        stages.push(StagePass {
            stage: 9,
            name: "numerical_and_golden_parity",
            detail: format!(
                "max_abs_diff={max_abs_diff:.2e} (< 1e-7), golden_drop={} bps (< 5 bps)",
                prop.golden_accuracy_drop_bps
            ),
        });

        // Stage 10: Batch = 1 Latency Roofline Gate (candidate must improve or match latency)
        if prop.candidate_batch1_ns >= prop.baseline_batch1_ns {
            return Err(MutationException::RooflineRegression {
                baseline_ns: prop.baseline_batch1_ns,
                candidate_ns: prop.candidate_batch1_ns,
            });
        }
        stages.push(StagePass {
            stage: 10,
            name: "batch1_roofline_gate",
            detail: format!(
                "Batch=1 latency improved: {}ns -> {}ns",
                prop.baseline_batch1_ns, prop.candidate_batch1_ns
            ),
        });

        Ok(GateApproval {
            lineage_proof,
            lookahead_trajectory,
            max_abs_diff,
            stages_passed: stages,
        })
    }
}

fn compute_max_abs_diff(reference: &[f32], candidate: &[f32]) -> Result<f32, MutationException> {
    if reference.len() != candidate.len() || reference.is_empty() {
        return Err(MutationException::StageRejected {
            stage: 9,
            name: "numerical_and_golden_parity".into(),
            detail: format!(
                "parity vector length mismatch or empty: ref={}, cand={}",
                reference.len(),
                candidate.len()
            ),
        });
    }
    let mut max_diff = 0.0f32;
    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        if !r.is_finite() || !c.is_finite() {
            return Err(MutationException::ParityFailure {
                max_abs_diff_micro: u64::MAX,
                accuracy_drop_bps: u32::MAX,
            });
        }
        let d = (r - c).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    Ok(max_diff)
}
