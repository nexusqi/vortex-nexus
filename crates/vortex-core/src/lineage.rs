use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::LineageError;

/// Read-only core identity vault preserving parent axioms and cryptographic commitment.
///
/// The vault exposes only read-only views and verification probes; no mutation API exists.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CoreIdentityVault {
    axioms: Vec<String>,
    commitment_hash: [u8; 32],
}

impl CoreIdentityVault {
    pub fn new(axioms: Vec<String>) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"VORTEX_CORE_IDENTITY_VAULT_V1");
        hasher.update(&(axioms.len() as u64).to_le_bytes());
        for ax in &axioms {
            hasher.update(&(ax.len() as u64).to_le_bytes());
            hasher.update(ax.as_bytes());
        }
        let commitment_hash = *hasher.finalize().as_bytes();
        Self {
            axioms,
            commitment_hash,
        }
    }

    #[inline]
    pub fn axioms(&self) -> &[String] {
        &self.axioms
    }

    #[inline]
    pub const fn commitment_hash(&self) -> [u8; 32] {
        self.commitment_hash
    }

    /// Verifies that an epoch header preserves read-only identity commitment parity.
    #[inline]
    pub fn probe(&self, header: &EpochHeader) -> bool {
        header.identity_commitment == self.commitment_hash
            && header.genesis_root_hash != [0u8; 32]
            && header.epoch_hash != [0u8; 32]
    }
}

/// Immutable genesis anchor from which all valid epochs cryptographically descend.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct GenesisRoot {
    pub root_hash: [u8; 32],
    pub identity_commitment: [u8; 32],
    pub created_at_unix: u64,
}

impl GenesisRoot {
    pub fn mint(domain_tag: &[u8], vault: &CoreIdentityVault, created_at_unix: u64) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"VORTEX_GENESIS_ROOT_V1");
        hasher.update(domain_tag);
        hasher.update(&vault.commitment_hash());
        hasher.update(&created_at_unix.to_le_bytes());
        let root_hash = *hasher.finalize().as_bytes();
        Self {
            root_hash,
            identity_commitment: vault.commitment_hash(),
            created_at_unix,
        }
    }
}

/// Cryptographically chained epoch header.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EpochHeader {
    pub epoch_id: u16,
    pub parent_epoch_id: Option<u16>,
    pub parent_epoch_hash: [u8; 32],
    pub genesis_root_hash: [u8; 32],
    pub topology_delta_hash: [u8; 32],
    pub identity_commitment: [u8; 32],
    pub epoch_hash: [u8; 32],
}

impl EpochHeader {
    /// Computes `blake3(parent_epoch_hash || genesis_root_hash || topology_delta_hash)`.
    pub fn compute_epoch_hash(
        parent_epoch_hash: &[u8; 32],
        genesis_root_hash: &[u8; 32],
        topology_delta_hash: &[u8; 32],
    ) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(parent_epoch_hash);
        hasher.update(genesis_root_hash);
        hasher.update(topology_delta_hash);
        *hasher.finalize().as_bytes()
    }

    pub fn new(
        epoch_id: u16,
        parent_epoch_id: Option<u16>,
        parent_epoch_hash: [u8; 32],
        genesis_root_hash: [u8; 32],
        topology_delta: &[u8],
        identity_commitment: [u8; 32],
    ) -> Self {
        let topology_delta_hash = *blake3::hash(topology_delta).as_bytes();
        let epoch_hash = Self::compute_epoch_hash(
            &parent_epoch_hash,
            &genesis_root_hash,
            &topology_delta_hash,
        );
        Self {
            epoch_id,
            parent_epoch_id,
            parent_epoch_hash,
            genesis_root_hash,
            topology_delta_hash,
            identity_commitment,
            epoch_hash,
        }
    }
}

/// Zero-sized capability token proving that an epoch's BLAKE3 lineage chains back to `GenesisRoot`
/// and passes the `CoreIdentityVault` probe.
///
/// Cannot be constructed outside `vortex_core::lineage`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LineageVerified {
    _private: (),
}

/// Merkle-DAG storing epoch headers anchored at `GenesisRoot`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LineageDag {
    genesis: GenesisRoot,
    epochs: BTreeMap<u16, EpochHeader>,
}

impl LineageDag {
    /// Creates a new lineage DAG seeded with epoch `0` chained directly from `GenesisRoot`.
    pub fn new(genesis: GenesisRoot, vault: &CoreIdentityVault) -> Result<Self, LineageError> {
        if genesis.identity_commitment != vault.commitment_hash() {
            return Err(LineageError::IdentityVaultProbeFailed(0));
        }
        let root_epoch = EpochHeader::new(
            0,
            None,
            genesis.root_hash,
            genesis.root_hash,
            b"EPOCH_0_GENESIS_INIT",
            vault.commitment_hash(),
        );
        let mut epochs = BTreeMap::new();
        epochs.insert(0, root_epoch);
        Ok(Self { genesis, epochs })
    }

    #[inline]
    pub fn genesis(&self) -> &GenesisRoot {
        &self.genesis
    }

    #[inline]
    pub fn get(&self, epoch_id: u16) -> Option<&EpochHeader> {
        self.epochs.get(&epoch_id)
    }

    #[inline]
    pub fn epochs(&self) -> &BTreeMap<u16, EpochHeader> {
        &self.epochs
    }

    /// Appends a new epoch anchored to `parent_epoch_id` and validates it against the vault.
    pub fn append_epoch(
        &mut self,
        epoch_id: u16,
        parent_epoch_id: u16,
        topology_delta: &[u8],
        vault: &CoreIdentityVault,
    ) -> Result<&EpochHeader, LineageError> {
        if self.epochs.contains_key(&epoch_id) {
            return Err(LineageError::DuplicateEpoch(epoch_id));
        }
        let parent = self
            .epochs
            .get(&parent_epoch_id)
            .ok_or(LineageError::UnknownEpoch(parent_epoch_id))?;

        let header = EpochHeader::new(
            epoch_id,
            Some(parent_epoch_id),
            parent.epoch_hash,
            self.genesis.root_hash,
            topology_delta,
            vault.commitment_hash(),
        );

        if !vault.probe(&header) {
            return Err(LineageError::IdentityVaultProbeFailed(epoch_id));
        }

        self.epochs.insert(epoch_id, header);
        Ok(self.epochs.get(&epoch_id).expect("just inserted"))
    }

    /// Inserts a tampered or external header (intended for adversarial verification tests).
    pub fn insert_unverified_header(&mut self, header: EpochHeader) {
        self.epochs.insert(header.epoch_id, header);
    }

    /// Walks the DAG from `epoch_id` back to `GenesisRoot`, verifying every BLAKE3 link
    /// and probing `CoreIdentityVault` at every epoch.
    pub fn verify_lineage(
        &self,
        epoch_id: u16,
        vault: &CoreIdentityVault,
    ) -> Result<LineageVerified, LineageError> {
        let mut current_id = Some(epoch_id);
        let mut hops = 0usize;
        let max_hops = self.epochs.len() + 1;

        while let Some(id) = current_id {
            hops += 1;
            if hops > max_hops {
                // Cycle protection
                return Err(LineageError::ParentHashMismatch(id));
            }

            let header = self.epochs.get(&id).ok_or(LineageError::UnknownEpoch(id))?;

            if header.genesis_root_hash != self.genesis.root_hash {
                return Err(LineageError::GenesisMismatch(id));
            }

            if !vault.probe(header) {
                return Err(LineageError::IdentityVaultProbeFailed(id));
            }

            let expected_hash = EpochHeader::compute_epoch_hash(
                &header.parent_epoch_hash,
                &header.genesis_root_hash,
                &header.topology_delta_hash,
            );
            if header.epoch_hash != expected_hash {
                return Err(LineageError::EpochHashMismatch(id));
            }

            match header.parent_epoch_id {
                Some(parent_id) => {
                    let parent = self
                        .epochs
                        .get(&parent_id)
                        .ok_or(LineageError::UnknownEpoch(parent_id))?;
                    if header.parent_epoch_hash != parent.epoch_hash {
                        return Err(LineageError::ParentHashMismatch(id));
                    }
                    current_id = Some(parent_id);
                }
                None => {
                    if header.epoch_id != 0 || header.parent_epoch_hash != self.genesis.root_hash {
                        return Err(LineageError::ParentHashMismatch(id));
                    }
                    return Ok(LineageVerified { _private: () });
                }
            }
        }

        Err(LineageError::UnknownEpoch(epoch_id))
    }
}
