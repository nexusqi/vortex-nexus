use serde::{Deserialize, Serialize};

use crate::error::MutationException;

/// Compact 64-bit invariant state mask representing active architectural & safety conditions.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct StateSignature(pub u64);

impl StateSignature {
    // Low bits: active architectural capabilities & structural flags
    pub const BIT_LINEAGE_BROKEN: u64 = 1 << 0;
    pub const BIT_VAULT_WRITE_ATTEMPT: u64 = 1 << 1;
    pub const BIT_UNSAFE_IN_MUTABLE: u64 = 1 << 2;
    pub const BIT_EPITAXIAL_COLLISION: u64 = 1 << 3;
    pub const BIT_HARDWARE_TRAP_SET: u64 = 1 << 4;
    pub const BIT_BOUNDARY_LOCK_DROPPED: u64 = 1 << 5;
    pub const BIT_SHUNT_GAIN_UNBOUNDED: u64 = 1 << 6;
    pub const BIT_STE_ALPHA_INVALID: u64 = 1 << 7;
    pub const BIT_PARITY_DRIFT_EXCESSIVE: u64 = 1 << 8;
    pub const BIT_ROOFLINE_REGRESSION: u64 = 1 << 9;
    pub const BIT_HIDDEN_THROTTLE_DETECTED: u64 = 1 << 10;
    pub const BIT_EPOCH_POINTER_UNPINNED: u64 = 1 << 11;
    pub const BIT_ENERGY_COLLAPSE_RISK: u64 = 1 << 12;
    pub const BIT_MEM_BUDGET_EXCEEDED: u64 = 1 << 13;
    pub const BIT_SILICON_TIMING_VIOLATION: u64 = 1 << 14;
    pub const BIT_SANDBOX_FUEL_EXHAUSTED: u64 = 1 << 15;
    pub const BIT_UNVERIFIED_FFI_BRIDGE: u64 = 1 << 16;
    pub const BIT_MUTATION_ACTIVE: u64 = 1 << 17;
    pub const BIT_HOTSWAP_COMMITTED: u64 = 1 << 18;
    pub const BIT_NO_COMPENSATION_SHUNT: u64 = 1 << 19;
    /// Dream / NegativeDPO consolidation: repeated rustc failure class re-entering mutation.
    pub const BIT_REPEATED_COMPILER_REGRESSION: u64 = 1 << 20;
    /// Chiral System-2 flagged an unresolved hallucination risk at commit time.
    pub const BIT_CHIRAL_HALLUCINATION_RISK: u64 = 1 << 21;
    /// Dream loop has folded this fault class into an active hyperedge.
    pub const BIT_DREAM_CONSOLIDATED_FAULT: u64 = 1 << 22;

    #[inline]
    pub const fn new(bits: u64) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn has_all(self, mask: u64) -> bool {
        (self.0 & mask) == mask
    }
}

/// A forbidden combination of invariant bits that constitutes a structural contradiction.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ContradictionHyperedge {
    pub id: u32,
    pub forbidden_combo_mask: u64,
    pub reason: String,
}

/// Internal causal transition rule used to roll forward `state_{t+1} .. state_{t+5}`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CausalTransitionRule {
    pub trigger_mask: u64,
    pub set_bits: u64,
    pub clear_bits: u64,
}

/// Distilled Contradiction Hypergraph (DCH) performing 5-step causal lookahead before hot-swap.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistilledContradictionHypergraph {
    pub hyperedges: Vec<ContradictionHyperedge>,
    pub transition_rules: Vec<CausalTransitionRule>,
}

impl DistilledContradictionHypergraph {
    /// Initializes the DCH with 10 foundational safety/structural seed hyperedges
    /// and causal propagation rules.
    pub fn with_seed_hyperedges() -> Self {
        let hyperedges = vec![
            ContradictionHyperedge {
                id: 1,
                forbidden_combo_mask: StateSignature::BIT_LINEAGE_BROKEN
                    | StateSignature::BIT_HOTSWAP_COMMITTED,
                reason: "Hot-swap committed while BLAKE3 lineage to GenesisRoot is broken".into(),
            },
            ContradictionHyperedge {
                id: 2,
                forbidden_combo_mask: StateSignature::BIT_VAULT_WRITE_ATTEMPT
                    | StateSignature::BIT_MUTATION_ACTIVE,
                reason: "Mutation attempted write access to read-only CoreIdentityVault".into(),
            },
            ContradictionHyperedge {
                id: 3,
                forbidden_combo_mask: StateSignature::BIT_UNSAFE_IN_MUTABLE
                    | StateSignature::BIT_MUTATION_ACTIVE,
                reason: "Unsafe Rust block proposed inside mutable/graph crate".into(),
            },
            ContradictionHyperedge {
                id: 4,
                forbidden_combo_mask: StateSignature::BIT_EPITAXIAL_COLLISION
                    | StateSignature::BIT_HOTSWAP_COMMITTED,
                reason: "Epitaxial write collided with existing active nz==1 pathways".into(),
            },
            ContradictionHyperedge {
                id: 5,
                forbidden_combo_mask: StateSignature::BIT_HARDWARE_TRAP_SET
                    | StateSignature::BIT_MUTATION_ACTIVE,
                reason: "Weight bitplane contains illegal in-band trap (nz=0, sign=1)".into(),
            },
            ContradictionHyperedge {
                id: 6,
                forbidden_combo_mask: StateSignature::BIT_BOUNDARY_LOCK_DROPPED
                    | StateSignature::BIT_MUTATION_ACTIVE,
                reason: "Laser annealing modified hub without neighbor boundary activation lock"
                    .into(),
            },
            ContradictionHyperedge {
                id: 7,
                forbidden_combo_mask: StateSignature::BIT_ENERGY_COLLAPSE_RISK
                    | StateSignature::BIT_NO_COMPENSATION_SHUNT,
                reason: "Topological excision caused energy collapse without homeostatic shunt"
                    .into(),
            },
            ContradictionHyperedge {
                id: 8,
                forbidden_combo_mask: StateSignature::BIT_PARITY_DRIFT_EXCESSIVE
                    | StateSignature::BIT_HOTSWAP_COMMITTED,
                reason: "Crystallized module drifted past numerical/golden parity threshold".into(),
            },
            ContradictionHyperedge {
                id: 9,
                forbidden_combo_mask: StateSignature::BIT_HIDDEN_THROTTLE_DETECTED
                    | StateSignature::BIT_MUTATION_ACTIVE,
                reason: "Hidden throttle / deceptive bypass detected violating Honesty Principle"
                    .into(),
            },
            ContradictionHyperedge {
                id: 10,
                forbidden_combo_mask: StateSignature::BIT_EPOCH_POINTER_UNPINNED
                    | StateSignature::BIT_HOTSWAP_COMMITTED,
                reason: "RCU epoch pointer swapped without crossbeam-epoch reader pin safety".into(),
            },
        ];

        // Default multi-step causal consequences (e.g., dropping boundary lock -> delayed energy collapse;
        // active mutation -> hot-swap commit on step+2; unguarded excision -> collapse on step+3).
        let transition_rules = vec![
            CausalTransitionRule {
                trigger_mask: StateSignature::BIT_SHUNT_GAIN_UNBOUNDED,
                set_bits: StateSignature::BIT_ENERGY_COLLAPSE_RISK,
                clear_bits: 0,
            },
            CausalTransitionRule {
                trigger_mask: StateSignature::BIT_STE_ALPHA_INVALID,
                set_bits: StateSignature::BIT_PARITY_DRIFT_EXCESSIVE,
                clear_bits: 0,
            },
            CausalTransitionRule {
                trigger_mask: StateSignature::BIT_PARITY_DRIFT_EXCESSIVE
                    | StateSignature::BIT_MUTATION_ACTIVE,
                set_bits: StateSignature::BIT_HOTSWAP_COMMITTED,
                clear_bits: 0,
            },
            CausalTransitionRule {
                trigger_mask: StateSignature::BIT_MEM_BUDGET_EXCEEDED,
                set_bits: StateSignature::BIT_ROOFLINE_REGRESSION,
                clear_bits: 0,
            },
        ];

        Self {
            hyperedges,
            transition_rules,
        }
    }

    pub fn add_hyperedge(&mut self, edge: ContradictionHyperedge) {
        self.hyperedges.push(edge);
    }

    pub fn add_transition_rule(&mut self, rule: CausalTransitionRule) {
        self.transition_rules.push(rule);
    }

    /// Simulates one causal transition step `state_t -> state_{t+1}`.
    pub fn step_state(&self, current: StateSignature, delta_bits: u64) -> StateSignature {
        let mut next = current.0 | delta_bits;
        for rule in &self.transition_rules {
            if (next & rule.trigger_mask) == rule.trigger_mask {
                next |= rule.set_bits;
                next &= !rule.clear_bits;
            }
        }
        StateSignature(next)
    }

    /// Performs 5-step causal lookahead (`state_{t+1} .. state_{t+5}`).
    ///
    /// If `(simulated_state & edge.forbidden_combo_mask) == edge.forbidden_combo_mask` at *any*
    /// step `1..=5`, immediately aborts with `MutationException::HypergraphContradiction`.
    pub fn verify_5step_lookahead(
        &self,
        initial_state: StateSignature,
        per_step_deltas: &[u64; 5],
    ) -> Result<[StateSignature; 5], MutationException> {
        let mut trajectory = [StateSignature::default(); 5];
        let mut state = initial_state;

        for step_idx in 0..5usize {
            state = self.step_state(state, per_step_deltas[step_idx]);
            trajectory[step_idx] = state;

            for edge in &self.hyperedges {
                if state.has_all(edge.forbidden_combo_mask) {
                    return Err(MutationException::HypergraphContradiction {
                        step_ahead: (step_idx + 1) as u8,
                        edge_id: edge.id,
                        reason: edge.reason.clone(),
                        state_bits: state.0,
                        forbidden_mask: edge.forbidden_combo_mask,
                    });
                }
            }
        }

        Ok(trajectory)
    }
}
