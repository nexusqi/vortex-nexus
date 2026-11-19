use std::fs::File;
use std::ops::Deref;
use std::path::Path;

use memmap2::{Mmap, MmapMut, MmapOptions};

use crate::error::CoreError;
use crate::trit::TritPlane64;

/// Size in bytes of one serialized `TritPlane64` (`nz: u64`, `sign: u64`).
pub const PLANE_STRIDE_BYTES: usize = 16;

/// Read-only memory-mapped buffer isolating `memmap2` `unsafe` inside `vortex-core`.
pub struct ReadOnlyMmap {
    mmap: Mmap,
}

impl ReadOnlyMmap {
    #[allow(unsafe_code)]
    pub fn open(path: &Path) -> Result<Self, CoreError> {
        let file = File::open(path)?;
        // SAFETY: File is opened read-only for immutable teacher/snapshot reading.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        Ok(Self { mmap })
    }
}

impl Deref for ReadOnlyMmap {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.mmap
    }
}

/// Copy-on-Write memory-mapped epoch arena storing `TritPlane64` blocks.
pub struct EpochArena {
    mmap: MmapMut,
    used_bytes: usize,
}

impl std::fmt::Debug for EpochArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EpochArena")
            .field("capacity_bytes", &self.mmap.len())
            .field("used_bytes", &self.used_bytes)
            .finish()
    }
}

impl EpochArena {
    /// Allocates an anonymous memory-mapped arena rounded up to `PLANE_STRIDE_BYTES`.
    pub fn new_anon(capacity_planes: usize) -> Result<Self, CoreError> {
        let capacity_bytes = capacity_planes
            .max(1)
            .checked_mul(PLANE_STRIDE_BYTES)
            .ok_or(CoreError::ArenaOutOfMemory {
                requested: usize::MAX,
                available: 0,
            })?;
        let mmap = MmapMut::map_anon(capacity_bytes)?;
        Ok(Self {
            mmap,
            used_bytes: 0,
        })
    }

    /// Maps an existing backing file with private Copy-on-Write (`MAP_PRIVATE`) semantics.
    ///
    /// Modifications made in this arena remain isolated in RAM and never corrupt the backing file.
    #[allow(unsafe_code)]
    pub fn open_file_cow(path: &Path, len_bytes: usize) -> Result<Self, CoreError> {
        let file = File::open(path)?;
        // SAFETY: The backing file is opened read-only and mapped with `map_copy` (MAP_PRIVATE CoW).
        // Caller guarantees external writers do not truncate the immutable snapshot file while mapped.
        let mmap = unsafe { MmapOptions::new().len(len_bytes).map_copy(&file)? };
        Ok(Self {
            mmap,
            used_bytes: 0,
        })
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.mmap.len()
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn as_used_slice(&self) -> &[u8] {
        &self.mmap[..self.used_bytes]
    }

    /// Reconstructs a CoW-isolated `EpochArena` from persisted snapshot bytes.
    pub fn from_raw_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        if bytes.len() % PLANE_STRIDE_BYTES != 0 {
            return Err(CoreError::InvalidArenaAccess {
                offset: 0,
                count: bytes.len(),
                capacity: bytes.len(),
            });
        }
        let planes = (bytes.len() / PLANE_STRIDE_BYTES).max(1);
        let mut arena = Self::new_anon(planes)?;
        if !bytes.is_empty() {
            arena.mmap[..bytes.len()].copy_from_slice(bytes);
            arena.used_bytes = bytes.len();
        }
        Ok(arena)
    }

    /// Creates an isolated Copy-on-Write clone of this arena for staging the next epoch.
    pub fn fork_cow(&self) -> Result<Self, CoreError> {
        let mut cloned = MmapMut::map_anon(self.mmap.len())?;
        cloned[..self.used_bytes].copy_from_slice(&self.mmap[..self.used_bytes]);
        Ok(Self {
            mmap: cloned,
            used_bytes: self.used_bytes,
        })
    }

    /// Grows anonymous capacity by `extra_planes` while preserving existing plane offsets
    /// (used when `EpitaxialHive` auto-spawns child banks beyond the bootstrap reservation).
    pub fn grow_capacity(&mut self, extra_planes: usize) -> Result<(), CoreError> {
        if extra_planes == 0 {
            return Ok(());
        }
        let cur_planes = self.mmap.len() / PLANE_STRIDE_BYTES;
        let new_planes = cur_planes
            .checked_add(extra_planes)
            .ok_or(CoreError::ArenaOutOfMemory {
                requested: usize::MAX,
                available: 0,
            })?;
        let new_bytes = new_planes
            .checked_mul(PLANE_STRIDE_BYTES)
            .ok_or(CoreError::ArenaOutOfMemory {
                requested: usize::MAX,
                available: 0,
            })?;
        let mut grown = MmapMut::map_anon(new_bytes)?;
        grown[..self.used_bytes].copy_from_slice(&self.mmap[..self.used_bytes]);
        self.mmap = grown;
        Ok(())
    }

    /// Appends a slice of `TritPlane64` blocks and returns the `u32` byte `ArenaOffset`.
    pub fn alloc_planes(&mut self, planes: &[TritPlane64]) -> Result<u32, CoreError> {
        let needed = planes
            .len()
            .checked_mul(PLANE_STRIDE_BYTES)
            .ok_or(CoreError::ArenaOutOfMemory {
                requested: usize::MAX,
                available: self.mmap.len() - self.used_bytes,
            })?;
        let available = self.mmap.len() - self.used_bytes;
        if needed > available {
            return Err(CoreError::ArenaOutOfMemory {
                requested: needed,
                available,
            });
        }

        let offset = self.used_bytes;
        let offset_u32 = u32::try_from(offset).map_err(|_| CoreError::ArenaOutOfMemory {
            requested: needed,
            available,
        })?;

        for (i, plane) in planes.iter().enumerate() {
            let start = offset + i * PLANE_STRIDE_BYTES;
            self.mmap[start..start + 8].copy_from_slice(&plane.nz.to_le_bytes());
            self.mmap[start + 8..start + 16].copy_from_slice(&plane.sign.to_le_bytes());
        }
        self.used_bytes += needed;
        Ok(offset_u32)
    }

    /// Overwrites existing planes in place at `offset` (used on a forked staging arena).
    pub fn write_planes_at(&mut self, offset: u32, planes: &[TritPlane64]) -> Result<(), CoreError> {
        let start_base = offset as usize;
        let needed = planes
            .len()
            .checked_mul(PLANE_STRIDE_BYTES)
            .ok_or(CoreError::InvalidArenaAccess {
                offset,
                count: planes.len(),
                capacity: self.mmap.len(),
            })?;
        let end = start_base.checked_add(needed).ok_or(CoreError::InvalidArenaAccess {
            offset,
            count: planes.len(),
            capacity: self.mmap.len(),
        })?;
        if end > self.used_bytes || start_base % PLANE_STRIDE_BYTES != 0 {
            return Err(CoreError::InvalidArenaAccess {
                offset,
                count: planes.len(),
                capacity: self.used_bytes,
            });
        }

        for (i, plane) in planes.iter().enumerate() {
            let s = start_base + i * PLANE_STRIDE_BYTES;
            self.mmap[s..s + 8].copy_from_slice(&plane.nz.to_le_bytes());
            self.mmap[s + 8..s + 16].copy_from_slice(&plane.sign.to_le_bytes());
        }
        Ok(())
    }

    /// Reads `count` planes starting at byte `offset`.
    pub fn read_planes(&self, offset: u32, count: usize) -> Result<Vec<TritPlane64>, CoreError> {
        let start_base = offset as usize;
        let needed = count
            .checked_mul(PLANE_STRIDE_BYTES)
            .ok_or(CoreError::InvalidArenaAccess {
                offset,
                count,
                capacity: self.used_bytes,
            })?;
        let end = start_base.checked_add(needed).ok_or(CoreError::InvalidArenaAccess {
            offset,
            count,
            capacity: self.used_bytes,
        })?;
        if end > self.used_bytes || start_base % PLANE_STRIDE_BYTES != 0 {
            return Err(CoreError::InvalidArenaAccess {
                offset,
                count,
                capacity: self.used_bytes,
            });
        }

        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let s = start_base + i * PLANE_STRIDE_BYTES;
            let nz = u64::from_le_bytes(self.mmap[s..s + 8].try_into().expect("8 bytes"));
            let sign = u64::from_le_bytes(self.mmap[s + 8..s + 16].try_into().expect("8 bytes"));
            out.push(TritPlane64 { nz, sign });
        }
        Ok(out)
    }
}
