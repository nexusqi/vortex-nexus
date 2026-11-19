use vortex_core::{
    tdot_zskip_slice, EpochArena, HubHandle, HubType, Trit, TritPlane64,
};
use vortex_surgeon::{
    CrystallizedHub, EpitaxialAppend, EpitaxialHive, HIVE_BANK_SLOTS, HIVE_PLANES_PER_SLOT,
};

use crate::error::DaemonError;

/// Looks up an exact epitaxial response across SimHash-filtered hive banks.
/// Returns `(response, skipped_blocks, checked_blocks, banks_probed)`.
pub fn hive_lookup_exact(
    hive: &EpitaxialHive,
    arena: &EpochArena,
    epoch_id: u16,
    prompt_or_trigger: &str,
    extra_idents: &[String],
) -> Result<Option<(String, usize, usize, usize)>, DaemonError> {
    let mut probes = vec![prompt_or_trigger.to_string()];
    for id in extra_idents {
        if !probes.iter().any(|p| p == id) {
            probes.push(id.clone());
        }
    }

    let mut skipped = 0usize;
    let mut checked = 0usize;
    let mut banks_probed = 0usize;

    for probe in &probes {
        let prefix = EpitaxialHive::prefix_for_trigger(probe);
        let trigger_key = encode_trigger_key_planes(probe);
        let bank_idxs = hive.banks_for_prefix(prefix);
        for &bi in &bank_idxs {
            let bank = &hive.banks[bi];
            banks_probed += 1;
            let handle = HubHandle::new(epoch_id, bank.handle.hub_type_raw(), bank.handle.arena_offset());
            let planes = arena.read_planes(
                handle.arena_offset(),
                (bank.slots as usize) * hive.planes_per_slot,
            )?;
            let slots = bank.slots as usize;
            for slot in 0..slots {
                let base = slot * hive.planes_per_slot;
                let key_slice = &planes[base..base + 2];
                if key_slice.iter().all(|p| p.nz == 0) {
                    continue;
                }
                let (dot, sk, trap) = tdot_zskip_slice(key_slice, &trigger_key)?;
                if trap {
                    return Err(vortex_core::CoreError::HardwareTrapDetected { lane_mask: 1 }.into());
                }
                skipped += sk;
                checked += 2;
                if dot == 128 {
                    let resp = decode_assoc_response_planes(
                        &planes[base + 2..base + hive.planes_per_slot],
                    );
                    return Ok(Some((resp, skipped, checked, banks_probed)));
                }
            }
        }
    }
    Ok(None)
}

/// Best assoc confidence in `[0, 1]` across filtered hive banks.
pub fn hive_best_assoc_confidence(
    hive: &EpitaxialHive,
    arena: &EpochArena,
    epoch_id: u16,
    prompt: &str,
    extra_idents: &[String],
) -> Result<f32, DaemonError> {
    let mut probes = vec![prompt.to_string()];
    for id in extra_idents {
        if !probes.iter().any(|p| p == id) {
            probes.push(id.clone());
        }
    }
    let mut best = 0.0f32;
    for probe in &probes {
        let prefix = EpitaxialHive::prefix_for_trigger(probe);
        let trigger_key = encode_trigger_key_planes(probe);
        for &bi in &hive.banks_for_prefix(prefix) {
            let bank = &hive.banks[bi];
            let handle = HubHandle::new(epoch_id, bank.handle.hub_type_raw(), bank.handle.arena_offset());
            let planes = arena.read_planes(
                handle.arena_offset(),
                (bank.slots as usize) * hive.planes_per_slot,
            )?;
            for slot in 0..(bank.slots as usize) {
                let base = slot * hive.planes_per_slot;
                let key_slice = &planes[base..base + 2];
                if key_slice.iter().all(|p| p.nz == 0) {
                    continue;
                }
                let (dot, _, trap) = tdot_zskip_slice(key_slice, &trigger_key)?;
                if trap {
                    return Err(vortex_core::CoreError::HardwareTrapDetected { lane_mask: 1 }.into());
                }
                best = best.max((dot as f32 / 128.0).clamp(0.0, 1.0));
            }
        }
    }
    Ok(best)
}

/// Inserts facts into the hive, spawning child banks when a prefix is full.
/// Returns `(bits_added, facts_written, banks_spawned)`.
pub fn hive_insert_facts(
    hive: &mut EpitaxialHive,
    staged_arena: &mut EpochArena,
    epoch_id: u16,
    frozen_neighbor: &CrystallizedHub,
    facts: &[(String, String)],
) -> Result<(u32, usize, usize), DaemonError> {
    let mut bits_added = 0u32;
    let mut facts_written = 0usize;
    let mut banks_spawned = 0usize;

    for (trig, resp) in facts {
        let prefix = EpitaxialHive::prefix_for_trigger(trig);
        let bank_idx = match hive.find_writable_bank(prefix) {
            Some(i) => i,
            None => {
                // Spawn a child bank dedicated to this SimHash prefix (0.0% forgetting).
                let need = hive.bank_slots * hive.planes_per_slot;
                let avail =
                    (staged_arena.capacity_bytes().saturating_sub(staged_arena.used_bytes())) / 16;
                if avail < need {
                    staged_arena.grow_capacity((need * 4).max(HIVE_BANK_SLOTS * HIVE_PLANES_PER_SLOT * 8))?;
                }
                let planes = vec![TritPlane64::ZERO; need];
                let off = staged_arena.alloc_planes(&planes)?;
                let handle = HubHandle::from_typed(epoch_id, HubType::EpitaxialAdapter, off);
                hive.spawn_child_bank(handle, prefix, hive.bank_slots)?;
                banks_spawned += 1;
                hive.banks.len() - 1
            }
        };

        let bank = hive.banks[bank_idx].clone();
        let total_planes = (bank.slots as usize) * hive.planes_per_slot;
        let mut assoc_hub = CrystallizedHub::from_arena(
            HubHandle::new(epoch_id, bank.handle.hub_type_raw(), bank.handle.arena_offset()),
            &format!("epitaxial_hive_bank_{}", bank.bank_id),
            staged_arena,
            total_planes,
        )?;

        let mut vacant = None;
        for s in 0..(bank.slots as usize) {
            let base = s * hive.planes_per_slot;
            if assoc_hub.planes[base..base + hive.planes_per_slot]
                .iter()
                .all(|p| p.nz == 0)
            {
                vacant = Some(s);
                break;
            }
        }
        let Some(slot) = vacant else {
            continue;
        };

        let mut additions = vec![TritPlane64::ZERO; total_planes];
        let key = encode_trigger_key_planes(trig);
        let resp_planes = encode_assoc_response_planes(resp);
        let base = slot * hive.planes_per_slot;
        additions[base] = key[0];
        additions[base + 1] = key[1];
        for (i, p) in resp_planes.into_iter().enumerate() {
            if base + 2 + i < additions.len() {
                additions[base + 2 + i] = p;
            }
        }

        let report = EpitaxialAppend::new(additions).apply(&mut assoc_hub, &[frozen_neighbor])?;
        assoc_hub.commit_to_cow_arena(staged_arena)?;
        // Refresh handle offset after CoW commit
        if let Some(b) = hive.banks.get_mut(bank_idx) {
            b.handle = HubHandle::new(
                epoch_id,
                b.handle.hub_type_raw(),
                assoc_hub.handle.arena_offset(),
            );
            b.occupied = b.occupied.saturating_add(1);
        }
        bits_added = bits_added.saturating_add(report.bits_added);
        facts_written += 1;
    }

    Ok((bits_added, facts_written, banks_spawned))
}

pub fn encode_trigger_key_planes(trigger: &str) -> [TritPlane64; 2] {
    let normalized = trigger.trim();
    let mut h0 = blake3::Hasher::new();
    h0.update(b"VORTEX_ASSOC_KEY_0:");
    h0.update(normalized.as_bytes());
    let b0 = *h0.finalize().as_bytes();

    let mut h1 = blake3::Hasher::new();
    h1.update(b"VORTEX_ASSOC_KEY_1:");
    h1.update(normalized.as_bytes());
    let b1 = *h1.finalize().as_bytes();

    let sign0 = u64::from_le_bytes(b0[0..8].try_into().unwrap());
    let sign1 = u64::from_le_bytes(b1[0..8].try_into().unwrap());
    [
        TritPlane64::new(u64::MAX, sign0),
        TritPlane64::new(u64::MAX, sign1),
    ]
}

pub fn encode_assoc_response_planes(response: &str) -> Vec<TritPlane64> {
    let bytes = response.as_bytes();
    let len = bytes.len().min(111);
    let mut planes = vec![TritPlane64::ZERO; HIVE_PLANES_PER_SLOT - 2];
    let mut packed_bytes = Vec::with_capacity(1 + len);
    packed_bytes.push(len as u8);
    packed_bytes.extend_from_slice(&bytes[..len]);

    for (byte_idx, &b) in packed_bytes.iter().enumerate() {
        let p_idx = byte_idx / 8;
        let bit_base = (byte_idx % 8) * 8;
        for bit in 0..8 {
            let lane = bit_base + bit;
            let val = if ((b >> bit) & 1) != 0 {
                Trit::PosOne
            } else {
                Trit::NegOne
            };
            let _ = planes[p_idx].set(lane, val);
        }
    }
    planes
}

pub fn decode_assoc_response_planes(planes: &[TritPlane64]) -> String {
    let mut len_u8 = 0u8;
    for bit in 0..8 {
        if let Ok(Trit::PosOne) = planes[0].get(bit) {
            len_u8 |= 1 << bit;
        }
    }
    let len = (len_u8 as usize).min(111);
    let mut out = Vec::with_capacity(len);
    for byte_idx in 1..=len {
        let p_idx = byte_idx / 8;
        let bit_base = (byte_idx % 8) * 8;
        let mut b = 0u8;
        for bit in 0..8 {
            if let Ok(Trit::PosOne) = planes[p_idx].get(bit_base + bit) {
                b |= 1 << bit;
            }
        }
        out.push(b);
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Allocates a fresh empty root bank for bootstrap.
pub fn alloc_root_hive_bank(
    arena: &mut EpochArena,
    epoch_id: u16,
) -> Result<(EpitaxialHive, HubHandle), DaemonError> {
    let planes = vec![TritPlane64::ZERO; HIVE_BANK_SLOTS * HIVE_PLANES_PER_SLOT];
    let off = arena.alloc_planes(&planes)?;
    let handle = HubHandle::from_typed(epoch_id, HubType::EpitaxialAdapter, off);
    let hive = EpitaxialHive::with_root_bank(handle, HIVE_BANK_SLOTS);
    Ok((hive, handle))
}
