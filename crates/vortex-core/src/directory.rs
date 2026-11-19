use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use crossbeam_epoch::{self as epoch, Atomic, Owned};
use serde::{Deserialize, Serialize};

use crate::arena::EpochArena;
use crate::error::CoreError;
use crate::handle::HubHandle;
use crate::lineage::LineageVerified;
use crate::trit::{tdot_zskip_slice, TritPlane64};

/// Active buffer slot in the double-buffered RCU directory.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum EpochSlot {
    EpochA,
    EpochB,
}

impl EpochSlot {
    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            Self::EpochA => Self::EpochB,
            Self::EpochB => Self::EpochA,
        }
    }
}

/// Metadata entry mapping a `HubHandle` to its arena span.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HubEntry {
    pub handle: HubHandle,
    pub plane_count: u32,
    pub label: String,
}

/// Immutable snapshot held in either `EpochA` or `EpochB`.
#[derive(Debug)]
pub struct EpochSnapshot {
    pub epoch_id: u16,
    pub slot: EpochSlot,
    pub arena: Arc<EpochArena>,
    pub hubs: BTreeMap<u64, HubEntry>,
}

impl EpochSnapshot {
    pub fn read_hub_planes(&self, handle: HubHandle) -> Result<Vec<TritPlane64>, CoreError> {
        if handle.epoch_id() != self.epoch_id {
            return Err(CoreError::EpochMismatch {
                handle_epoch: handle.epoch_id(),
                snapshot_epoch: self.epoch_id,
            });
        }
        let entry = self
            .hubs
            .get(&handle.as_u64())
            .ok_or(CoreError::HubNotFound {
                handle: handle.as_u64(),
                epoch_id: self.epoch_id,
            })?;
        self.arena
            .read_planes(handle.arena_offset(), entry.plane_count as usize)
    }
}

/// Double-buffered lock-free RCU `HubDirectory` (`EpochA` / `EpochB` zero-copy switching).
///
/// Readers pin `crossbeam_epoch` and access the currently active snapshot without locks.
/// Writers construct the next epoch into the inactive slot and atomically swap the pointer
/// only when holding a valid [`LineageVerified`] capability token.
pub struct HubDirectory {
    active: Atomic<EpochSnapshot>,
    publish_lock: Mutex<EpochSlot>,
}

impl HubDirectory {
    pub fn new(
        _proof: &LineageVerified,
        epoch_id: u16,
        arena: EpochArena,
        hubs: Vec<HubEntry>,
    ) -> Self {
        let hub_map = hubs.into_iter().map(|h| (h.handle.as_u64(), h)).collect();
        let initial = EpochSnapshot {
            epoch_id,
            slot: EpochSlot::EpochA,
            arena: Arc::new(arena),
            hubs: hub_map,
        };
        Self {
            active: Atomic::new(initial),
            publish_lock: Mutex::new(EpochSlot::EpochA),
        }
    }

    /// Executes a read-only closure against the currently active epoch snapshot under an RCU pin.
    #[allow(unsafe_code)]
    pub fn read_with<F, R>(&self, _proof: &LineageVerified, f: F) -> R
    where
        F: FnOnce(&EpochSnapshot) -> R,
    {
        let guard = epoch::pin();
        let shared = self.active.load(Ordering::Acquire, &guard);
        // SAFETY: `active` is always initialized to a valid heap-allocated `EpochSnapshot`,
        // and retired snapshots are only freed via `guard.defer_destroy` after all pinned readers exit.
        let snapshot = unsafe { shared.deref() };
        f(snapshot)
    }

    /// Evaluates `tdot_zskip_slice` for a hub in the active snapshot.
    pub fn eval_hub_dot(
        &self,
        proof: &LineageVerified,
        handle: HubHandle,
        inputs: &[TritPlane64],
    ) -> Result<(i32, usize, bool), CoreError> {
        self.read_with(proof, |snap| {
            let weights = snap.read_hub_planes(handle)?;
            tdot_zskip_slice(&weights, inputs)
        })
    }

    /// Publishes a new epoch into the opposite double-buffer slot (`EpochA` <-> `EpochB`)
    /// and atomically switches the active epoch pointer.
    #[allow(unsafe_code)]
    pub fn publish_next_epoch(
        &self,
        _proof: &LineageVerified,
        epoch_id: u16,
        arena: EpochArena,
        hubs: Vec<HubEntry>,
    ) -> EpochSlot {
        let mut current_slot = self.publish_lock.lock().expect("publish lock poisoned");
        let next_slot = current_slot.opposite();
        let hub_map = hubs.into_iter().map(|h| (h.handle.as_u64(), h)).collect();

        let next_snapshot = Owned::new(EpochSnapshot {
            epoch_id,
            slot: next_slot,
            arena: Arc::new(arena),
            hubs: hub_map,
        });

        let guard = epoch::pin();
        let prev = self.active.swap(next_snapshot, Ordering::AcqRel, &guard);
        if !prev.is_null() {
            // SAFETY: `prev` was allocated via `Atomic::new` / `Owned::new` and just unlinked from
            // `self.active`. `crossbeam_epoch` delays drop until no reader holds a reference to `prev`.
            unsafe {
                guard.defer_destroy(prev);
            }
        }
        *current_slot = next_slot;
        next_slot
    }
}

impl Drop for HubDirectory {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        let guard = epoch::pin();
        let current = self.active.swap(epoch::Shared::null(), Ordering::AcqRel, &guard);
        if !current.is_null() {
            // SAFETY: `&mut self` guarantees exclusive ownership at drop time; no concurrent readers exist.
            unsafe {
                drop(current.into_owned());
            }
        }
    }
}
