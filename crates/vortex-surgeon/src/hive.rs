use serde::{Deserialize, Serialize};
use vortex_core::{HubHandle, TritPlane64};

use crate::error::SurgeonError;

/// Slots per epitaxial bank (SimHash-filtered). Keep modest so lookup stays \< 50 µs.
pub const HIVE_BANK_SLOTS: usize = 64;
/// Planes per association slot (2 key + 14 response) — matches legacy assoc layout.
pub const HIVE_PLANES_PER_SLOT: usize = 16;

/// Metadata for one bank inside the multi-bank epitaxial hive.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EpitaxialHiveBank {
    pub bank_id: u16,
    /// Upper 8 bits of trigger SimHash / BLAKE3 used as a bloom-style bank filter.
    pub simhash_prefix: u8,
    pub handle: HubHandle,
    pub occupied: u16,
    pub slots: u16,
}

/// Hierarchical epitaxial fact store: banks indexed by SimHash prefix, auto-spawning
/// child banks when a prefix's vacant `nz == 0` slots are exhausted (`0.0%` forgetting).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EpitaxialHive {
    pub banks: Vec<EpitaxialHiveBank>,
    pub bank_slots: usize,
    pub planes_per_slot: usize,
    pub next_bank_id: u16,
}

impl Default for EpitaxialHive {
    fn default() -> Self {
        Self {
            banks: Vec::new(),
            bank_slots: HIVE_BANK_SLOTS,
            planes_per_slot: HIVE_PLANES_PER_SLOT,
            next_bank_id: 0,
        }
    }
}

impl EpitaxialHive {
    pub fn new_empty() -> Self {
        Self::default()
    }

    /// Boots the hive with a single root bank already allocated in `EpochArena`.
    pub fn with_root_bank(handle: HubHandle, slots: usize) -> Self {
        Self {
            banks: vec![EpitaxialHiveBank {
                bank_id: 0,
                simhash_prefix: 0,
                handle,
                occupied: 0,
                slots: slots as u16,
            }],
            bank_slots: slots,
            planes_per_slot: HIVE_PLANES_PER_SLOT,
            next_bank_id: 1,
        }
    }

    #[inline]
    pub fn total_capacity(&self) -> usize {
        self.banks
            .iter()
            .map(|b| b.slots as usize)
            .sum::<usize>()
            .max(self.bank_slots)
    }

    #[inline]
    pub fn total_occupied(&self) -> usize {
        self.banks.iter().map(|b| b.occupied as usize).sum()
    }

    #[inline]
    pub fn bank_count(&self) -> usize {
        self.banks.len()
    }

    /// Deterministic bank prefix from a trigger string (top 8 bits of BLAKE3).
    pub fn prefix_for_trigger(trigger: &str) -> u8 {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"VORTEX_HIVE_BANK_V1:");
        hasher.update(trigger.trim().as_bytes());
        hasher.finalize().as_bytes()[0]
    }

    /// Banks whose prefix matches `prefix` (exact filter). Empty => caller may scan all.
    pub fn banks_for_prefix(&self, prefix: u8) -> Vec<usize> {
        let mut hits: Vec<usize> = self
            .banks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.simhash_prefix == prefix)
            .map(|(i, _)| i)
            .collect();
        if hits.is_empty() {
            // Fallback: root bank 0 always participates for legacy single-bank snapshots.
            if !self.banks.is_empty() {
                hits.push(0);
            }
        }
        hits
    }

    /// Finds a bank with vacant slots for `prefix`, or returns `None` if a child must spawn.
    pub fn find_writable_bank(&self, prefix: u8) -> Option<usize> {
        // Prefer an existing under-capacity bank for this SimHash prefix.
        if let Some(i) = self
            .banks
            .iter()
            .enumerate()
            .find(|(_, b)| {
                b.simhash_prefix == prefix && (b.occupied as usize) < (b.slots as usize)
            })
            .map(|(i, _)| i)
        {
            return Some(i);
        }
        // No bank for this prefix yet: fill the under-capacity root bank first (legacy path),
        // then stamp its prefix on first write via caller... we keep root as prefix 0 only.
        // Returning None forces `spawn_child_bank` for a dedicated prefix bank.
        None
    }

    /// Registers a newly allocated child bank (caller allocates planes in `EpochArena`).
    pub fn spawn_child_bank(
        &mut self,
        handle: HubHandle,
        simhash_prefix: u8,
        slots: usize,
    ) -> Result<&EpitaxialHiveBank, SurgeonError> {
        if self.next_bank_id == u16::MAX {
            return Err(SurgeonError::PlaneCountMismatch {
                target_planes: self.banks.len(),
                patch_planes: 0,
            });
        }
        let bank = EpitaxialHiveBank {
            bank_id: self.next_bank_id,
            simhash_prefix,
            handle,
            occupied: 0,
            slots: slots as u16,
        };
        self.next_bank_id = self.next_bank_id.saturating_add(1);
        self.banks.push(bank);
        Ok(self.banks.last().expect("just pushed"))
    }

    pub fn mark_occupied(&mut self, bank_idx: usize, n: u16) {
        if let Some(b) = self.banks.get_mut(bank_idx) {
            b.occupied = b.occupied.saturating_add(n).min(b.slots);
        }
    }

    pub fn planes_per_bank(&self) -> usize {
        self.bank_slots * self.planes_per_slot
    }

    /// Encodes a trigger into a dual-plane key (shared with daemon assoc encoding style).
    pub fn encode_trigger_key(trigger: &str) -> [TritPlane64; 2] {
        let normalized = trigger.trim();
        let mut h0 = blake3::Hasher::new();
        h0.update(b"VORTEX_ASSOC_KEY_0:");
        h0.update(normalized.as_bytes());
        let b0 = *h0.finalize().as_bytes();

        let mut h1 = blake3::Hasher::new();
        h1.update(b"VORTEX_ASSOC_KEY_1:");
        h1.update(normalized.as_bytes());
        let b1 = *h1.finalize().as_bytes();

        [
            TritPlane64::new(u64::MAX, u64::from_le_bytes(b0[0..8].try_into().unwrap())),
            TritPlane64::new(u64::MAX, u64::from_le_bytes(b1[0..8].try_into().unwrap())),
        ]
    }
}
