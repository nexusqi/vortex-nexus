use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::arena::{EpochArena, ReadOnlyMmap};
use crate::directory::HubEntry;
use crate::error::{CoreError, LineageError};
use crate::lineage::{CoreIdentityVault, GenesisRoot, LineageDag, LineageVerified};

const SNAPSHOT_MAGIC: &[u8; 8] = b"VRTXSNAP";
const SNAPSHOT_VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoreSnapshotMetadata {
    pub genesis_root: GenesisRoot,
    pub identity_vault: CoreIdentityVault,
    pub lineage_dag: LineageDag,
    pub current_epoch_id: u16,
    pub hub_entries: Vec<HubEntry>,
    pub extension_payload: Vec<u8>,
}

/// Verified snapshot lifted via zero-copy `ReadOnlyMmap` (`memmap2`).
pub struct LoadedCoreSnapshot {
    pub metadata: CoreSnapshotMetadata,
    pub arena: EpochArena,
    pub lineage_proof: LineageVerified,
}

/// Persists `GenesisRoot`, `CoreIdentityVault`, full `LineageDag`, `EpochArena` bitplanes,
/// `HubEntry` directory, and serialized upper-crate extension payload into a BLAKE3-sealed `.vortex` file.
pub fn save_core_snapshot(
    path: &Path,
    metadata: &CoreSnapshotMetadata,
    arena: &EpochArena,
) -> Result<usize, CoreError> {
    let meta_bytes = serde_json::to_vec(metadata)
        .map_err(|e| LineageError::InvalidSnapshotFormat(e.to_string()))?;
    let arena_bytes = arena.as_used_slice();

    let mut buf = Vec::with_capacity(8 + 4 + 8 + 8 + meta_bytes.len() + arena_bytes.len() + 32);
    buf.extend_from_slice(SNAPSHOT_MAGIC);
    buf.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    buf.extend_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(arena_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(&meta_bytes);
    buf.extend_from_slice(arena_bytes);

    let seal = *blake3::hash(&buf).as_bytes();
    buf.extend_from_slice(&seal);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    file.sync_all()?;
    Ok(buf.len())
}

/// Opens a `.vortex` snapshot via `ReadOnlyMmap`, verifies the full-file BLAKE3 seal,
/// checks `GenesisRoot` parity against `parent_genesis_root`, and verifies the entire `LineageDag`.
///
/// Even a single bit flip anywhere in the file returns `CoreError::Lineage(LineageError::SnapshotIntegrityTampered | GenesisMismatch | ...)`.
pub fn load_core_snapshot_mmap(
    path: &Path,
    parent_genesis_root: &GenesisRoot,
) -> Result<LoadedCoreSnapshot, CoreError> {
    let mmap = ReadOnlyMmap::open(path)?;
    let bytes: &[u8] = &mmap;

    // Header (28 bytes) + BLAKE3 trailer (32 bytes)
    if bytes.len() < 28 + 32 {
        return Err(LineageError::InvalidSnapshotFormat("snapshot truncated".into()).into());
    }
    if &bytes[0..8] != SNAPSHOT_MAGIC {
        return Err(LineageError::InvalidSnapshotFormat("invalid magic header".into()).into());
    }

    let version = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes"));
    if version != SNAPSHOT_VERSION {
        return Err(
            LineageError::InvalidSnapshotFormat(format!("unsupported version {version}")).into(),
        );
    }

    let payload_end = bytes.len() - 32;
    let stored_seal = &bytes[payload_end..];
    let computed_seal = *blake3::hash(&bytes[..payload_end]).as_bytes();
    if stored_seal != computed_seal {
        return Err(LineageError::SnapshotIntegrityTampered {
            expected_hex: blake3::Hash::from_bytes(
                stored_seal.try_into().unwrap_or([0u8; 32]),
            )
            .to_hex()
            .to_string(),
            actual_hex: blake3::Hash::from_bytes(computed_seal).to_hex().to_string(),
        }
        .into());
    }

    let meta_len = u64::from_le_bytes(bytes[12..20].try_into().expect("8 bytes")) as usize;
    let arena_len = u64::from_le_bytes(bytes[20..28].try_into().expect("8 bytes")) as usize;

    let meta_end = 28usize
        .checked_add(meta_len)
        .ok_or_else(|| LineageError::InvalidSnapshotFormat("meta_len overflow".into()))?;
    let arena_end = meta_end
        .checked_add(arena_len)
        .ok_or_else(|| LineageError::InvalidSnapshotFormat("arena_len overflow".into()))?;
    if arena_end != payload_end {
        return Err(LineageError::InvalidSnapshotFormat("section length mismatch".into()).into());
    }

    let metadata: CoreSnapshotMetadata = serde_json::from_slice(&bytes[28..meta_end])
        .map_err(|e| LineageError::InvalidSnapshotFormat(e.to_string()))?;

    // Check GenesisRoot parity against parent anchor
    if &metadata.genesis_root != parent_genesis_root
        || metadata.lineage_dag.genesis() != parent_genesis_root
    {
        return Err(LineageError::GenesisMismatch(metadata.current_epoch_id).into());
    }

    // Verify full BLAKE3 epoch chain back to GenesisRoot and CoreIdentityVault probe
    let lineage_proof = metadata
        .lineage_dag
        .verify_lineage(metadata.current_epoch_id, &metadata.identity_vault)?;

    // Lift EpochArena bitplanes directly from verified mmap slice
    let arena = EpochArena::from_raw_bytes(&bytes[meta_end..arena_end])?;

    Ok(LoadedCoreSnapshot {
        metadata,
        arena,
        lineage_proof,
    })
}

/// Sidecar path for a parent-facing `GenesisRoot` pubkey next to a `.vortex` snapshot
/// (`genesis.vortex` → `genesis.genesis.pub`).
pub fn genesis_pub_sidecar_path(snapshot_path: &Path) -> PathBuf {
    snapshot_path.with_extension("genesis.pub")
}

/// Persists a compact JSON `GenesisRoot` so a later CLI `--load` can resume without re-minting.
pub fn save_genesis_pub(path: &Path, genesis: &GenesisRoot) -> Result<usize, CoreError> {
    let bytes = serde_json::to_vec_pretty(genesis)
        .map_err(|e| LineageError::InvalidSnapshotFormat(e.to_string()))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, &bytes)?;
    Ok(bytes.len())
}

/// Loads a previously exported `.genesis.pub` parent anchor.
pub fn load_genesis_pub(path: &Path) -> Result<GenesisRoot, CoreError> {
    let bytes = std::fs::read(path)?;
    serde_json::from_slice(&bytes)
        .map_err(|e| LineageError::InvalidSnapshotFormat(e.to_string()).into())
}
