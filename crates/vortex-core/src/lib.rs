#![deny(unsafe_op_in_unsafe_fn)]

//! # vortex-core
//!
//! Foundational runtime primitives for the Vortex Autopoietic Core:
//! - [`trit`]: Dual-rail balanced ternary bitplanes (`TritPlane64`) and multiplierless `tdot_zskip_64`.
//! - [`handle`]: Packed 64-bit generational handles (`HubHandle`).
//! - [`lineage`]: `GenesisRoot`, `CoreIdentityVault`, BLAKE3 `EpochHeader` Merkle-DAG, and zero-sized `LineageVerified` token.
//! - [`arena`]: Copy-on-Write (`memmap2`) epoch arena.
//! - [`directory`]: Double-buffered lock-free RCU `HubDirectory` (`EpochA` / `EpochB` switching).

pub mod arena;
pub mod chiral;
pub mod directory;
pub mod error;
pub mod handle;
pub mod hotpath;
pub mod lineage;
pub mod lut;
pub mod sampler;
pub mod snapshot;
pub mod tokenizer;
pub mod trit;

pub use arena::{EpochArena, ReadOnlyMmap};
pub use chiral::{
    antithesis_logits, chiral_dissonance_logits, chiral_dissonance_planes, chiral_twin,
    chiral_twin_phased, CHIRAL_SYSTEM2_THRESHOLD,
};
pub use directory::{EpochSlot, EpochSnapshot, HubDirectory, HubEntry};
pub use error::{CoreError, LineageError, LineageVerificationError};
pub use handle::{HubHandle, HubType};
pub use hotpath::{
    bench_hotpath_candidate, candidate_beats_baseline, quantize_row_baseline, quantize_row_swar,
    AsmTelemetry, F32Block64, HotPathChampionMetrics, HotPathDispatchTable, HotPathImplKind,
    HotPathSlot, PlaneBlock8, QuantizeOut64,
};
pub use lineage::{CoreIdentityVault, EpochHeader, GenesisRoot, LineageDag, LineageVerified};
pub use lut::{
    tdot_lut4_batch, tdot_lut4_batch_f32_into, tdot_lut4_batch_into, Lut4Scratch,
    Lut4WeightTable, LUT4_STATES, NIBBLES_PER_PLANE,
};
pub use sampler::{has_repeated_ngram, sample_next_token_antiloop, AntiLoopSamplerConfig};
pub use snapshot::{
    genesis_pub_sidecar_path, load_core_snapshot_mmap, load_genesis_pub, save_core_snapshot,
    save_genesis_pub, CoreSnapshotMetadata, LoadedCoreSnapshot,
};
pub use tokenizer::{trailing_utf8_needed, BpeMergeRule, VortexTokenizer};
pub use trit::{tdot_zskip_64, tdot_zskip_slice, TdotResult, Trit, TritPlane64};
