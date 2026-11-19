#![forbid(unsafe_code)]

//! # vortex-foundry
//!
//! Metabolic Foundry for Open-Source Teacher Distillation & Neuro-Crystallization:
//! - [`teacher`]: Zero-copy `.safetensors` teacher loader (`SafetensorsTeacher`).
//! - [`fwht`]: $O(d \log d)$ JEV Fast Walsh-Hadamard Transform (`fwht_inplace`, `fwht_align_padded`,
//!   `fwht_align_matrix_rows`).
//! - [`crystallizer`]: Progressive STE crystallizer (`ProgressiveSteCrystallizer`) that anneals
//!   $\alpha(t): 0.0 \to 1.0$ and drops `f32` latent shadow weights from RAM upon crystallization.
//! - [`fractal`]: Fractal block deduplication (`FractalCrystal`) replacing self-similar `TritPlane64`
//!   blocks with `(fractal_seed_id: u16, sign_xor_mask: u64)` references.

pub mod corpus_trainer;
pub mod crystallizer;
pub mod error;
pub mod fractal;
pub mod fwht;
pub mod hf_config;
pub mod hf_fixture;
pub mod permute;
pub mod streaming;
pub mod teacher;

pub use corpus_trainer::{
    apply_context_highway_logits, build_semantic_concept_nodes, build_ternary_context_highway,
    collect_workspace_corpus, encode_causal_ssm_context, encode_context_vector,
    encode_semantic_simhash, hash_context_trit_plane, CorpusEpochMetric, CorpusTrainer,
    CorpusTrainerConfig, IndexedContextHighway, SemanticConceptNode, TernaryContextTransition,
    TrainedCorpusArtifact, BUILTIN_VORTEX_MANIFESTO,
};

pub use crystallizer::{
    absmean_threshold, absmean_threshold_factor, pack_trits_to_planes, quantize_ternary,
    CrystallizedMatrix, ProgressiveSteCrystallizer,
};
pub use error::FoundryError;
pub use fractal::{
    FractalBlockRef, FractalCompressPolicy, FractalCrystal, FRACTAL_INLINE_SEED,
};
pub use fwht::{
    excess_kurtosis, fwht_align_matrix_rows, fwht_align_matrix_rows_block64,
    fwht_align_padded, fwht_align_padded_block64, fwht_block64_slice, fwht_inplace, pad_to_block64,
};
pub use permute::SparsityColumnPermuter;
pub use streaming::{
    generate_synthetic_safetensors_checkpoint, optimal_ternary_row_scale,
    LayerCrystallizationTelemetry, StreamingModelCrystallizer, StreamingReport,
    SyntheticCheckpointConfig, TrainingBottleneck, STREAMING_MAX_PEAK_RAM_BYTES,
};
pub use hf_config::{
    canonicalize_donor_tensor_name, donor_tensor_aliases, load_rmsnorm_gamma, resolve_donor_paths,
    HuggingFaceModelConfig, ResolvedDonorPaths,
};
pub use hf_fixture::{write_mini_hf_donor_directory, MiniHfDonorSpec};
pub use teacher::{bf16_to_f32, f16_to_f32, f32_to_bf16, SafetensorsTeacher};
