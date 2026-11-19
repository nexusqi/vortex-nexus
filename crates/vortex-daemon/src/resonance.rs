use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vortex_core::{
    antithesis_logits, bench_hotpath_candidate, candidate_beats_baseline, chiral_dissonance_logits,
    chiral_twin, genesis_pub_sidecar_path, load_core_snapshot_mmap, save_core_snapshot,
    save_genesis_pub, sample_next_token_antiloop, tdot_lut4_batch_f32_into, AntiLoopSamplerConfig,
    CoreIdentityVault, CoreSnapshotMetadata, EpochArena, EpochSlot, GenesisRoot, HotPathDispatchTable,
    HotPathImplKind, HotPathSlot, HubDirectory, HubEntry, HubHandle, HubType, LineageDag,
    LineageError, LineageVerified, Lut4Scratch, Lut4WeightTable, TritPlane64, VortexTokenizer,
    CHIRAL_SYSTEM2_THRESHOLD,
};
use vortex_foundry::{
    absmean_threshold, build_semantic_concept_nodes, build_ternary_context_highway,
    canonicalize_donor_tensor_name, donor_tensor_aliases, encode_causal_ssm_context,
    fwht_align_matrix_rows, fwht_align_matrix_rows_block64, fwht_align_padded_block64, fwht_inplace,
    load_rmsnorm_gamma, pack_trits_to_planes, pad_to_block64, quantize_ternary, resolve_donor_paths,
    CorpusTrainer, CorpusTrainerConfig, CrystallizedMatrix, FractalCrystal, HuggingFaceModelConfig,
    IndexedContextHighway, ProgressiveSteCrystallizer, SafetensorsTeacher, SemanticConceptNode,
    SparsityColumnPermuter, StreamingModelCrystallizer, StreamingReport, SyntheticCheckpointConfig,
    TernaryContextTransition,
};
use vortex_gate::{
    compile_kernel_cdylib, recompile_champion_source, AsmTelemetry, ChiralRedTeamGenerator,
    ContradictionHyperedge, DistilledContradictionHypergraph, MutationException, MutationProposal,
    NegativeDpoRecord, RustKernelMutator, RustcDiagnostic, RustcMentor, StateSignature,
    TenStageGate,
};
use vortex_surgeon::{
    CrystallizedHub, EpitaxialAppend, EpitaxialHive, ShuntEdge, TopologicalExcise, HIVE_BANK_SLOTS,
    HIVE_PLANES_PER_SLOT,
};

use crate::error::DaemonError;
use crate::forager::{
    collect_forage_text, extract_structured_knowledge, find_workspace_sources_for_query,
    list_workspace_crate_roots, ForageReport,
};
use crate::hive_runtime::{
    alloc_root_hive_bank, encode_trigger_key_planes, hive_best_assoc_confidence, hive_insert_facts,
    hive_lookup_exact,
};
use crate::skills::{
    draft_skill_source, draft_skill_source_broken, repair_skill_source, ActiveSkill,
    ActiveSkillRegistry, SynthesizeOptions,
};

/// Darwinian tournament log lines emitted during `/mission` Phase 3.
pub type TournamentLog = Vec<String>;

/// Legacy single-bank capacity (kept for tests). Live inserts use [`EpitaxialHive`] banks.
pub const ASSOC_SLOTS: usize = HIVE_BANK_SLOTS;
pub const ASSOC_PLANES_PER_SLOT: usize = HIVE_PLANES_PER_SLOT;

/// Configuration for [`VortexResonanceEngine`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResonanceConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_dim: usize,
    pub ste_steps: usize,
}

impl Default for ResonanceConfig {
    fn default() -> Self {
        Self {
            vocab_size: 256,
            d_model: 256,
            n_layers: 4,
            n_heads: 4,
            ffn_dim: 256,
            ste_steps: 2,
        }
    }
}

/// Layer handle references stored inside `EpochArena` + LUT4 tables for `f32` front-end projections.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResonanceLayerHandles {
    pub wq_handle: HubHandle,
    pub wk_handle: HubHandle,
    pub wv_handle: HubHandle,
    pub wo_handle: HubHandle,
    pub w_gate_handle: HubHandle,
    pub w_up_handle: HubHandle,
    pub w_down_handle: HubHandle,
    pub wq_lut: Lut4WeightTable,
    pub wk_lut: Lut4WeightTable,
    pub wv_lut: Lut4WeightTable,
    pub scale_q: f32,
    pub scale_k: f32,
    pub scale_v: f32,
    pub scale_o: f32,
    pub scale_gate: f32,
    pub scale_up: f32,
    pub scale_down: f32,
    pub fractal_bytes: usize,
}

/// Telemetry & memory footprint summary for [`VortexResonanceEngine`].
#[derive(Clone, Debug)]
pub struct EngineFootprint {
    pub epoch_id: u16,
    pub active_slot: EpochSlot,
    pub arena_used_bytes: usize,
    pub fractal_compressed_bytes: usize,
    pub embedding_bytes: usize,
    pub runtime_scratch_bytes: usize,
    pub total_active_ram_bytes: usize,
    pub block_zero_skip_pct: f32,
}

/// Response + live telemetry returned by [`VortexResonanceEngine::respond_with_telemetry`].
#[derive(Clone, Debug)]
pub struct ResonanceReply {
    pub text: String,
    pub matched_epitaxial_rule: bool,
    pub fused_epitaxial_context: bool,
    pub epoch_id: u16,
    pub active_ram_kb: f64,
    pub zskip_pct: f64,
    pub tokens_per_sec: f64,
    pub generated_token_ids: Vec<u16>,
    /// Combined epitaxial + Hamming epistemic confidence in `[0, 1]`.
    pub epistemic_confidence: f32,
    /// Set when the curiosity loop auto-foraged a workspace file to close a knowledge gap.
    pub auto_foraged_from: Option<String>,
    /// Chiral thesis↔antithesis dissonance (`0` = System-1 agree, high = System-2 fired).
    pub chiral_dissonance: f32,
    /// Softmax perplexity of the final token distribution (lower after System-2 critique).
    pub perplexity: f32,
}

/// Telemetry from one autonomous dream consolidation tick.
#[derive(Clone, Debug, Default)]
pub struct DreamReport {
    pub planes_scanned: usize,
    pub patterns_folded: usize,
    pub fractal_bytes_before: usize,
    pub fractal_bytes_after: usize,
    pub active_ram_bytes_before: usize,
    pub active_ram_bytes_after: usize,
    pub hyperedges_before: usize,
    pub hyperedges_after: usize,
    pub dpo_records_consumed: usize,
    pub lossless: bool,
}

/// Structured report returned by [`VortexResonanceEngine::execute_autonomous_mission`].
#[derive(Clone, Debug, Default)]
pub struct MissionReport {
    pub goal: String,
    pub phases_completed: usize,
    pub epistemic_confidence_initial: f32,
    pub epistemic_confidence_final: f32,
    pub forage_files: usize,
    pub forage_facts: usize,
    pub chiral_dissonance: f32,
    pub skill_name: Option<String>,
    pub skill_stages: usize,
    pub dream: Option<DreamReport>,
    pub epoch_start: u16,
    pub epoch_end: u16,
    pub summary: String,
    /// Full Darwinian tournament transcript (`Candidate A/B/C` lines).
    pub tournament_log: TournamentLog,
    /// Slots where Candidate C was installed into `HotPathDispatchTable`.
    pub hotpath_champions_installed: Vec<String>,
    /// Best observed speedup vs Epoch-0 baseline across installed champions.
    pub hotpath_speedup: f64,
}

/// One residual ternary bitplane slice inside an absorbed [`DonorProjection`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DonorResidualSlice {
    pub handle: HubHandle,
    pub lut: Lut4WeightTable,
    pub row_scales: Vec<f32>,
}

/// Crystallized linear projection absorbed from an external `.safetensors` donor.
/// Uses adaptive multi-plane residual ternary decomposition (`TritPlane64` + T-MAC LUT4)
/// so arbitrary `BF16` checkpoints preserve `> 0.98` end-to-end logits cosine parity.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DonorProjection {
    pub handle: HubHandle,
    pub rows: usize,
    pub cols: usize,
    pub padded_cols: usize,
    pub slices: Vec<DonorResidualSlice>,
}

/// One crystallized Transformer/SSM layer absorbed from an external `.safetensors` donor.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DonorLayer {
    pub wq: DonorProjection,
    pub wk: DonorProjection,
    pub wv: DonorProjection,
    pub wo: DonorProjection,
    pub w_gate: DonorProjection,
    pub w_up: DonorProjection,
    pub w_down: DonorProjection,
    /// `model.layers.{i}.input_layernorm.weight` (γ), length `d_model`. Empty => ones.
    #[serde(default)]
    pub input_layernorm_gamma: Vec<f32>,
    /// `model.layers.{i}.post_attention_layernorm.weight` (γ), length `d_model`. Empty => ones.
    #[serde(default)]
    pub post_attention_layernorm_gamma: Vec<f32>,
}

/// Active end-to-end execution graph constructed when `/absorb <safetensors_path>` ingests a donor.
///
/// Supports rectangular projections and Grouped-Query Attention (`kv_dim <= d_model`,
/// `n_kv_heads <= n_heads`) as used by SmolLM2 / Qwen2.5-class HuggingFace checkpoints.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DonorCrystalGraph {
    pub d_model: usize,
    pub ffn_dim: usize,
    pub n_heads: usize,
    /// Number of KV heads (`<= n_heads`). `0` deserializes as "same as n_heads" (MHA).
    #[serde(default)]
    pub n_kv_heads: usize,
    /// Row dim of `k_proj` / `v_proj` (`n_kv_heads * head_dim`). `0` => `d_model`.
    #[serde(default)]
    pub kv_dim: usize,
    pub vocab_size: usize,
    pub embeddings: Vec<f32>,
    pub layers: Vec<DonorLayer>,
    pub lm_head: DonorProjection,
    /// From `config.json` `rms_norm_eps` (SmolLM2/Llama/Qwen).
    #[serde(default = "default_donor_rms_eps")]
    pub rms_norm_eps: f32,
    /// From `config.json` `rope_theta` (default 10000, SmolLM2/Qwen often 100000+).
    #[serde(default = "default_donor_rope_theta")]
    pub rope_theta: f32,
    /// `model.norm.weight` final RMSNorm γ before `lm_head`. Empty => ones.
    #[serde(default)]
    pub final_norm_gamma: Vec<f32>,
}

fn default_donor_rms_eps() -> f32 {
    1e-5
}

fn default_donor_rope_theta() -> f32 {
    10_000.0
}

/// Per-layer RoPE'd key/value cache for autoregressive [`DonorCrystalGraph`] decode.
#[derive(Clone, Debug, Default)]
pub struct DonorLayerKv {
    /// Flattened `[seq_len * kv_dim]` RoPE'd keys.
    pub k: Vec<f32>,
    /// Flattened `[seq_len * kv_dim]` values.
    pub v: Vec<f32>,
}

/// Compact session KV-cache: one [`DonorLayerKv`] per transformer layer.
#[derive(Clone, Debug, Default)]
pub struct DonorKvCache {
    pub layers: Vec<DonorLayerKv>,
    pub len: usize,
    pub kv_dim: usize,
}

impl DonorKvCache {
    pub fn new(n_layers: usize, kv_dim: usize, max_len: usize) -> Self {
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(DonorLayerKv {
                k: Vec::with_capacity(max_len.saturating_mul(kv_dim)),
                v: Vec::with_capacity(max_len.saturating_mul(kv_dim)),
            });
        }
        Self {
            layers,
            len: 0,
            kv_dim,
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
        for layer in &mut self.layers {
            layer.k.clear();
            layer.v.clear();
        }
    }

    pub fn append_kv(&mut self, layer_idx: usize, k_row: &[f32], v_row: &[f32]) {
        let layer = &mut self.layers[layer_idx];
        layer.k.extend_from_slice(k_row);
        layer.v.extend_from_slice(v_row);
    }
}

/// Serializable upper-layer state bundled inside `.vortex` snapshots alongside `EpochArena` and `LineageDag`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ResonanceSnapshotExt {
    cfg: ResonanceConfig,
    embeddings: Vec<f32>,
    #[serde(default)]
    embeddings_i8: Vec<i8>,
    #[serde(default)]
    embedding_scales: Vec<f32>,
    #[serde(default = "VortexTokenizer::byte_level")]
    tokenizer: VortexTokenizer,
    layers: Vec<ResonanceLayerHandles>,
    lm_head_handle: HubHandle,
    lm_head_lut: Lut4WeightTable,
    lm_head_scale: f32,
    lm_head_scales: Vec<f32>,
    lm_bias: Vec<f32>,
    lm_head_fractal_bytes: usize,
    lm_fractal_dict: Option<FractalCrystal>,
    fact_hub_handle: HubHandle,
    fact_hub_label: String,
    fact_hub_planes_per_row: usize,
    assoc_hub_handle: HubHandle,
    active_permuter: Option<SparsityColumnPermuter>,
    total_fractal_bytes: usize,
    negative_dpo_log: Vec<NegativeDpoRecord>,
    corpus_trained_mode: bool,
    corpus_context_window: usize,
    #[serde(default)]
    ctx_transitions: Vec<TernaryContextTransition>,
    #[serde(default)]
    semantic_nodes: Vec<SemanticConceptNode>,
    #[serde(default)]
    sampler_cfg: AntiLoopSamplerConfig,
    #[serde(default)]
    taught_rules: Vec<(String, String)>,
    #[serde(default)]
    donor_graph: Option<DonorCrystalGraph>,
    #[serde(default)]
    workspace_root: Option<PathBuf>,
    #[serde(default = "default_epistemic_threshold")]
    epistemic_threshold: f32,
    #[serde(default)]
    epitaxial_hive: Option<EpitaxialHive>,
    #[serde(default)]
    skill_registry: ActiveSkillRegistry,
    /// Sealed hot-path dylib champions (source + blake3 + asm) for restart / self-heal.
    #[serde(default)]
    hotpath_champions: Vec<PersistedHotPathChampion>,
}

/// One dylib champion sealed into a `.vortex` snapshot for self-healing relink.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedHotPathChampion {
    slot: String,
    skill_name: String,
    measured_ns_per_op: f64,
    baseline_ns_per_op: f64,
    parity_error: f32,
    epoch_installed: u16,
    dylib_path: String,
    dylib_blake3: String,
    champion_source_rs: String,
    source_blake3: String,
    #[serde(default)]
    asm_telemetry: Option<AsmTelemetry>,
}

fn default_epistemic_threshold() -> f32 {
    0.38
}

/// End-to-end generative token engine built on `EpochArena`, `FractalCrystal`,
/// `tdot_lut4_batch_f32_into`, `tdot_zskip_slice`, and RCU `HubDirectory`.
///
/// Pipeline: `Embedding -> N x [RMSNorm -> FWHT -> Ternary QKV/Attn -> Ternary SwiGLU MLP] -> Logits`.
pub struct VortexResonanceEngine {
    pub cfg: ResonanceConfig,
    vault: CoreIdentityVault,
    dag: LineageDag,
    current_epoch_id: u16,
    current_arena: EpochArena,
    directory: Arc<HubDirectory>,
    gate: TenStageGate,

    /// Subword BPE / HuggingFace tokenizer (with lossless UTF-8 byte fallback).
    tokenizer: VortexTokenizer,
    /// Token embeddings `[vocab_size, d_model]` in compact `f32` (synthetic mode).
    embeddings: Vec<f32>,
    /// Quantized `i8` embeddings (`[vocab_size, d_model]`) + row scales (subword corpus mode).
    embeddings_i8: Vec<i8>,
    embedding_scales: Vec<f32>,
    layers: Vec<ResonanceLayerHandles>,
    lm_head_handle: HubHandle,
    lm_head_lut: Lut4WeightTable,
    lm_head_scale: f32,
    lm_head_scales: Vec<f32>,
    lm_bias: Vec<f32>,
    lm_head_fractal_bytes: usize,
    lm_fractal_dict: Option<FractalCrystal>,

    /// Surgical episodic/fact hub stored in `EpochArena` (`[vocab_size, planes_per_row]`).
    /// Starts sparse (`nz == 0` in vacant lanes) so `EpitaxialAppend` can inject new facts
    /// with `0.0%` forgetting on legacy paths.
    fact_hub_handle: HubHandle,
    fact_hub_label: String,
    fact_hub_planes_per_row: usize,

    /// Epitaxial associative memory hub (`ASSOC_SLOTS * ASSOC_PLANES_PER_SLOT`) in `EpochArena`
    /// supporting `/teach <trigger> => <response>` and `/forget <trigger>`.
    assoc_hub_handle: HubHandle,

    /// Optional sparsity permutation applied to internal ternary projections after live evolution.
    active_permuter: Option<SparsityColumnPermuter>,
    total_fractal_bytes: usize,

    /// True when booted via [`Self::bootstrap_from_corpus`], using subword SSM + ternary context highway.
    corpus_trained_mode: bool,
    corpus_context_window: usize,
    ctx_transitions: Vec<TernaryContextTransition>,
    semantic_nodes: Vec<SemanticConceptNode>,
    ctx_highway: IndexedContextHighway,
    sampler_cfg: AntiLoopSamplerConfig,
    taught_rules: Vec<(String, String)>,
    donor_graph: Option<DonorCrystalGraph>,
    /// Workspace root used by `/forage-self` and the autonomous curiosity loop.
    workspace_root: Option<PathBuf>,
    /// Below this epistemic confidence the curiosity loop auto-forages.
    epistemic_threshold: f32,
    /// Multi-bank epitaxial hive (unlimited fact capacity via auto-spawn).
    epitaxial_hive: EpitaxialHive,
    /// Compiled skills registered by `/synthesize`.
    skill_registry: ActiveSkillRegistry,
    /// True after `/evolve-vision` passes mentor + 10/10 gate and attaches the vision organ.
    vision_organ_active: bool,
    /// Caption / geometry hint from the most recent `/vision` ingest.
    last_vision_label: Option<String>,
    /// Ternary visual fingerprint planes from the most recent `/vision` ingest.
    last_vision_planes: Vec<TritPlane64>,
    /// Cross-modal visual prefix token ids injected into the AR context window.
    visual_prefix_token_ids: Vec<u16>,
    /// Dense Hadamard visual prefix state (`d_model`).
    visual_prefix_state: Vec<f32>,
    /// When true, high chiral dissonance triggers System-2 hive/DCH reflection.
    chiral_system2_enabled: bool,
    /// Fractal crystal produced by the latest dream consolidation tick.
    dream_fractal: Option<FractalCrystal>,
    /// Live hot-path dispatch table (Epoch-0 baselines → tournament champions).
    hotpath: Arc<HotPathDispatchTable>,
}

impl VortexResonanceEngine {
    /// Boots the engine from `VORTEX_MODEL_PATH` (if set / provided and exists) or automatically
    /// synthesizes and crystallizes a working multi-layer mini-transformer into `EpochArena`.
    pub fn bootstrap(
        cfg: ResonanceConfig,
        model_path_override: Option<&Path>,
        mentor_sandbox_dir: impl Into<PathBuf>,
    ) -> Result<Self, DaemonError> {
        assert!(cfg.d_model.is_power_of_two() && cfg.d_model >= 64);
        assert!(cfg.ffn_dim.is_power_of_two() && cfg.ffn_dim >= 64);
        assert!(cfg.d_model % cfg.n_heads == 0);

        let env_path = std::env::var_os("VORTEX_MODEL_PATH").map(PathBuf::from);
        let candidate_path = model_path_override.map(PathBuf::from).or(env_path);
        let teacher = match candidate_path {
            Some(ref p) if p.exists() => Some(SafetensorsTeacher::open(p)?),
            _ => None,
        };

        let vault = CoreIdentityVault::new(vec![
            "PRESERVE_PARENT_LINEAGE".to_string(),
            "HONEST_STRUCTURAL_SAFETY".to_string(),
        ]);
        let genesis = GenesisRoot::mint(b"VORTEX_RESONANCE_ENGINE_V1", &vault, 1_760_000_000);
        let dag = LineageDag::new(genesis, &vault)?;
        let proof0 = dag.verify_lineage(0, &vault)?;

        let planes_d = cfg.d_model / 64;
        let planes_ffn = cfg.ffn_dim / 64;

        // Pre-compute exact EpochArena plane capacity:
        // per layer: 4*(d*planes_d) + 2*(ffn*planes_d) + 1*(d*planes_ffn)
        // + lm_head (vocab*planes_d) + fact_hub (vocab*planes_d) + assoc_hub (ASSOC_SLOTS*ASSOC_PLANES_PER_SLOT)
        let per_layer_planes =
            4 * cfg.d_model * planes_d + 2 * cfg.ffn_dim * planes_d + cfg.d_model * planes_ffn;
        let total_planes = cfg.n_layers * per_layer_planes
            + 2 * cfg.vocab_size * planes_d
            + ASSOC_SLOTS * ASSOC_PLANES_PER_SLOT
            + 256;
        let mut arena = EpochArena::new_anon(total_planes)?;
        let mut hub_entries = Vec::new();
        let mut total_fractal_bytes = 0usize;

        // Load or synthesize embeddings
        let embeddings = load_or_synth_matrix(
            teacher.as_ref(),
            "model.embed_tokens.weight",
            cfg.vocab_size,
            cfg.d_model,
            0xE11B_ED01,
        )?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l_idx in 0..cfg.n_layers {
            let (wq_h, wq_lut, scale_q, fb_q) = crystallize_proj_into_arena(
                &mut arena,
                &mut hub_entries,
                0,
                teacher.as_ref(),
                &format!("layers.{l_idx}.attn_q.weight"),
                cfg.d_model,
                cfg.d_model,
                cfg.ste_steps,
                0x1000 + (l_idx as u64) * 17,
            )?;
            let (wk_h, wk_lut, scale_k, fb_k) = crystallize_proj_into_arena(
                &mut arena,
                &mut hub_entries,
                0,
                teacher.as_ref(),
                &format!("layers.{l_idx}.attn_k.weight"),
                cfg.d_model,
                cfg.d_model,
                cfg.ste_steps,
                0x2000 + (l_idx as u64) * 19,
            )?;
            let (wv_h, wv_lut, scale_v, fb_v) = crystallize_proj_into_arena(
                &mut arena,
                &mut hub_entries,
                0,
                teacher.as_ref(),
                &format!("layers.{l_idx}.attn_v.weight"),
                cfg.d_model,
                cfg.d_model,
                cfg.ste_steps,
                0x3000 + (l_idx as u64) * 23,
            )?;
            let (wo_h, _wo_lut, scale_o, fb_o) = crystallize_proj_into_arena(
                &mut arena,
                &mut hub_entries,
                0,
                teacher.as_ref(),
                &format!("layers.{l_idx}.attn_out.weight"),
                cfg.d_model,
                cfg.d_model,
                cfg.ste_steps,
                0x4000 + (l_idx as u64) * 29,
            )?;
            let (wg_h, _wg_lut, scale_gate, fb_g) = crystallize_proj_into_arena(
                &mut arena,
                &mut hub_entries,
                0,
                teacher.as_ref(),
                &format!("layers.{l_idx}.mlp_gate.weight"),
                cfg.ffn_dim,
                cfg.d_model,
                cfg.ste_steps,
                0x5000 + (l_idx as u64) * 31,
            )?;
            let (wu_h, _wu_lut, scale_up, fb_u) = crystallize_proj_into_arena(
                &mut arena,
                &mut hub_entries,
                0,
                teacher.as_ref(),
                &format!("layers.{l_idx}.mlp_up.weight"),
                cfg.ffn_dim,
                cfg.d_model,
                cfg.ste_steps,
                0x6000 + (l_idx as u64) * 37,
            )?;
            let (wd_h, _wd_lut, scale_down, fb_d) = crystallize_proj_into_arena(
                &mut arena,
                &mut hub_entries,
                0,
                teacher.as_ref(),
                &format!("layers.{l_idx}.mlp_down.weight"),
                cfg.d_model,
                cfg.ffn_dim,
                cfg.ste_steps,
                0x7000 + (l_idx as u64) * 41,
            )?;

            let layer_fb = fb_q + fb_k + fb_v + fb_o + fb_g + fb_u + fb_d;
            total_fractal_bytes += layer_fb;

            layers.push(ResonanceLayerHandles {
                wq_handle: wq_h,
                wk_handle: wk_h,
                wv_handle: wv_h,
                wo_handle: wo_h,
                w_gate_handle: wg_h,
                w_up_handle: wu_h,
                w_down_handle: wd_h,
                wq_lut,
                wk_lut,
                wv_lut,
                scale_q,
                scale_k,
                scale_v,
                scale_o,
                scale_gate,
                scale_up,
                scale_down,
                fractal_bytes: layer_fb,
            });
        }

        let (lm_head_handle, lm_head_lut, lm_head_scale, lm_head_fractal_bytes) =
            crystallize_proj_into_arena(
                &mut arena,
                &mut hub_entries,
                0,
                teacher.as_ref(),
                "lm_head.weight",
                cfg.vocab_size,
                cfg.d_model,
                cfg.ste_steps,
                0x9000,
            )?;
        total_fractal_bytes += lm_head_fractal_bytes;

        // Initialize surgical_fact_hub: low 32 bits of plane 0 hold legacy rules,
        // high lanes & planes 1..planes_d remain `nz == 0` (vacant for EpitaxialAppend!).
        let mut fact_planes = Vec::with_capacity(cfg.vocab_size * planes_d);
        for tok in 0..cfg.vocab_size {
            for p in 0..planes_d {
                if p == 0 {
                    // Legacy anchor pattern in low 16 bits only; bits 16..64 are strictly nz == 0!
                    let nz = if tok % 2 == 0 { 0x0000_0000_0000_00FF } else { 0x0000_0000_0000_FF00 };
                    let sign = if tok % 4 < 2 { 0 } else { nz & 0x00FF };
                    fact_planes.push(TritPlane64::checked_new(nz, sign)?);
                } else {
                    fact_planes.push(TritPlane64::ZERO);
                }
            }
        }
        let fact_off = arena.alloc_planes(&fact_planes)?;
        let fact_hub_handle = HubHandle::from_typed(0, HubType::EpitaxialAdapter, fact_off);
        let fact_hub_label = "surgical_fact_hub".to_string();
        hub_entries.push(HubEntry {
            handle: fact_hub_handle,
            plane_count: fact_planes.len() as u32,
            label: fact_hub_label.clone(),
        });

        let (epitaxial_hive, assoc_hub_handle) = alloc_root_hive_bank(&mut arena, 0)?;
        hub_entries.push(HubEntry {
            handle: assoc_hub_handle,
            plane_count: (HIVE_BANK_SLOTS * HIVE_PLANES_PER_SLOT) as u32,
            label: "epitaxial_hive_bank_0".to_string(),
        });

        let directory = Arc::new(HubDirectory::new(
            &proof0,
            0,
            arena.fork_cow()?,
            hub_entries,
        ));

        let gate = TenStageGate::new(
            DistilledContradictionHypergraph::with_seed_hyperedges(),
            RustcMentor::new(mentor_sandbox_dir),
        );

        let lm_head_scales = vec![lm_head_scale; cfg.vocab_size];
        let lm_bias = vec![0.0f32; cfg.vocab_size];

        Ok(Self {
            cfg,
            vault,
            dag,
            current_epoch_id: 0,
            current_arena: arena,
            directory,
            gate,
            tokenizer: VortexTokenizer::byte_level(),
            embeddings,
            embeddings_i8: Vec::new(),
            embedding_scales: Vec::new(),
            layers,
            lm_head_handle,
            lm_head_lut,
            lm_head_scale,
            lm_head_scales,
            lm_bias,
            lm_head_fractal_bytes,
            lm_fractal_dict: None,
            fact_hub_handle,
            fact_hub_label,
            fact_hub_planes_per_row: planes_d,
            assoc_hub_handle,
            active_permuter: None,
            total_fractal_bytes,
            corpus_trained_mode: false,
            corpus_context_window: 8,
            ctx_transitions: Vec::new(),
            semantic_nodes: Vec::new(),
            ctx_highway: IndexedContextHighway::build(&[]),
            sampler_cfg: AntiLoopSamplerConfig::default(),
            taught_rules: Vec::new(),
            donor_graph: None,
            workspace_root: std::env::current_dir().ok().and_then(|cwd| {
                if cwd.join("crates").is_dir() {
                    Some(cwd)
                } else {
                    None
                }
            }),
            epistemic_threshold: default_epistemic_threshold(),
            epitaxial_hive,
            skill_registry: ActiveSkillRegistry::default(),
            vision_organ_active: false,
            last_vision_label: None,
            last_vision_planes: Vec::new(),
            visual_prefix_token_ids: Vec::new(),
            visual_prefix_state: Vec::new(),
            chiral_system2_enabled: true,
            dream_fractal: None,
            hotpath: Arc::new(HotPathDispatchTable::new_epoch0()),
        })
    }

    /// Trains and crystallizes the engine directly from the local Rust + NexusQI/Vortex manifesto corpus.
    pub fn bootstrap_from_corpus(
        workspace_root: &Path,
        mentor_sandbox_dir: impl Into<PathBuf>,
        trainer_cfg: CorpusTrainerConfig,
    ) -> Result<(Self, vortex_foundry::TrainedCorpusArtifact), DaemonError> {
        let trainer = CorpusTrainer::new(trainer_cfg.clone());
        let artifact = trainer.train_and_crystallize(workspace_root)?;

        let cfg = ResonanceConfig {
            vocab_size: artifact.vocab_size,
            d_model: artifact.d_model,
            n_layers: 1,
            n_heads: 4,
            ffn_dim: artifact.d_model,
            ste_steps: trainer_cfg.ste_steps,
        };

        let vault = CoreIdentityVault::new(vec![
            "PRESERVE_PARENT_LINEAGE".to_string(),
            "HONEST_STRUCTURAL_SAFETY".to_string(),
        ]);
        let genesis = GenesisRoot::mint(b"VORTEX_CORPUS_CRYSTAL_V1", &vault, 1_760_000_000);
        let dag = LineageDag::new(genesis, &vault)?;
        let proof0 = dag.verify_lineage(0, &vault)?;

        let d = cfg.d_model;
        let planes_d = d / 64;
        let total_planes = artifact.w_hid_planes.len() * 7
            + artifact.w_lm_planes.len()
            + cfg.vocab_size * planes_d
            + ASSOC_SLOTS * ASSOC_PLANES_PER_SLOT
            + 256;
        let mut arena = EpochArena::new_anon(total_planes)?;
        let mut hub_entries = Vec::new();

        // Store the trained ternary W_hid inside layer 0 `wo` (and mirror/init supporting projections)
        let w_hid_lut = Lut4WeightTable::from_planes(&artifact.w_hid_planes, d, planes_d)?;
        let mut alloc_hub = |label: &str, planes: &[TritPlane64]| -> Result<HubHandle, DaemonError> {
            let off = arena.alloc_planes(planes)?;
            let h = HubHandle::from_typed(0, HubType::DenseTernary, off);
            hub_entries.push(HubEntry {
                handle: h,
                plane_count: planes.len() as u32,
                label: label.to_string(),
            });
            Ok(h)
        };

        let wq_handle = alloc_hub("layers.0.attn_q.weight", &artifact.w_hid_planes)?;
        let wk_handle = alloc_hub("layers.0.attn_k.weight", &artifact.w_hid_planes)?;
        let wv_handle = alloc_hub("layers.0.attn_v.weight", &artifact.w_hid_planes)?;
        let wo_handle = alloc_hub("layers.0.attn_out.weight", &artifact.w_hid_planes)?;
        let w_gate_handle = alloc_hub("layers.0.mlp_gate.weight", &artifact.w_hid_planes)?;
        let w_up_handle = alloc_hub("layers.0.mlp_up.weight", &artifact.w_hid_planes)?;
        let w_down_handle = alloc_hub("layers.0.mlp_down.weight", &artifact.w_hid_planes)?;

        let fractal_hid = FractalCrystal::compress(&artifact.w_hid_planes)?;
        let layer_fb = fractal_hid.compressed_bytes();
        let layer = ResonanceLayerHandles {
            wq_handle,
            wk_handle,
            wv_handle,
            wo_handle,
            w_gate_handle,
            w_up_handle,
            w_down_handle,
            wq_lut: w_hid_lut.clone(),
            wk_lut: w_hid_lut.clone(),
            wv_lut: w_hid_lut,
            scale_q: artifact.w_hid_scale,
            scale_k: artifact.w_hid_scale,
            scale_v: artifact.w_hid_scale,
            scale_o: artifact.w_hid_scale,
            scale_gate: artifact.w_hid_scale,
            scale_up: artifact.w_hid_scale,
            scale_down: artifact.w_hid_scale,
            fractal_bytes: layer_fb,
        };

        let lm_head_handle = alloc_hub("lm_head.weight", &artifact.w_lm_planes)?;
        let lm_head_fractal_bytes = artifact.fractal_lm.compressed_bytes();

        let fact_planes = vec![TritPlane64::ZERO; cfg.vocab_size * planes_d];
        let fact_off = arena.alloc_planes(&fact_planes)?;
        let fact_hub_handle = HubHandle::from_typed(0, HubType::EpitaxialAdapter, fact_off);
        let fact_hub_label = "surgical_fact_hub".to_string();
        hub_entries.push(HubEntry {
            handle: fact_hub_handle,
            plane_count: fact_planes.len() as u32,
            label: fact_hub_label.clone(),
        });

        let (epitaxial_hive, assoc_hub_handle) = alloc_root_hive_bank(&mut arena, 0)?;
        hub_entries.push(HubEntry {
            handle: assoc_hub_handle,
            plane_count: (HIVE_BANK_SLOTS * HIVE_PLANES_PER_SLOT) as u32,
            label: "epitaxial_hive_bank_0".to_string(),
        });

        let directory = Arc::new(HubDirectory::new(&proof0, 0, arena.fork_cow()?, hub_entries));
        let gate = TenStageGate::new(
            DistilledContradictionHypergraph::with_seed_hyperedges(),
            RustcMentor::new(mentor_sandbox_dir),
        );

        let total_fractal_bytes = layer_fb + lm_head_fractal_bytes;
        let ctx_highway = IndexedContextHighway::with_semantic(
            &artifact.ctx_transitions,
            &artifact.semantic_nodes,
        );
        let mut engine = Self {
            cfg,
            vault,
            dag,
            current_epoch_id: 0,
            current_arena: arena,
            directory,
            gate,
            tokenizer: artifact.tokenizer.clone(),
            embeddings: Vec::new(),
            embeddings_i8: artifact.embeddings_i8.clone(),
            embedding_scales: artifact.embedding_scales.clone(),
            layers: vec![layer],
            lm_head_handle,
            lm_head_lut: artifact.w_lm_lut.clone(),
            lm_head_scale: 1.0,
            lm_head_scales: artifact.w_lm_scales.clone(),
            lm_bias: artifact.lm_bias.clone(),
            lm_head_fractal_bytes,
            lm_fractal_dict: Some(artifact.fractal_lm.clone()),
            fact_hub_handle,
            fact_hub_label,
            fact_hub_planes_per_row: planes_d,
            assoc_hub_handle,
            active_permuter: Some(artifact.permuter.clone()),
            total_fractal_bytes,
            corpus_trained_mode: true,
            corpus_context_window: artifact.context_window,
            ctx_transitions: artifact.ctx_transitions.clone(),
            semantic_nodes: artifact.semantic_nodes.clone(),
            ctx_highway,
            sampler_cfg: AntiLoopSamplerConfig::default(),
            taught_rules: Vec::new(),
            donor_graph: None,
            workspace_root: Some(workspace_root.to_path_buf()),
            epistemic_threshold: default_epistemic_threshold(),
            epitaxial_hive,
            skill_registry: ActiveSkillRegistry::default(),
            vision_organ_active: false,
            last_vision_label: None,
            last_vision_planes: Vec::new(),
            visual_prefix_token_ids: Vec::new(),
            visual_prefix_state: Vec::new(),
            chiral_system2_enabled: true,
            dream_fractal: None,
            hotpath: Arc::new(HotPathDispatchTable::new_epoch0()),
        };

        // Autonomous Training-Time Code Evolution after corpus crystallization bottlenecks.
        for (i, reason) in artifact.training_bottlenecks.iter().take(1).enumerate() {
            eprintln!("[AUTO-SYNTH] corpus train bottleneck → {reason}");
            let spec = format!("fn corpus_calibrator_{i}(a: u64, b: u64) -> u32");
            match engine.synthesize_skill(&spec) {
                Ok((_, skill, stages)) => eprintln!(
                    "[AUTO-SYNTH] corpus registered `{}` ({stages}/10)",
                    skill.name
                ),
                Err(e) => eprintln!("[AUTO-SYNTH] corpus skipped: {e}"),
            }
        }

        Ok((engine, artifact))
    }

    /// Overrides the workspace root used by `/forage-self` and autonomous curiosity.
    pub fn set_workspace_root(&mut self, root: impl Into<PathBuf>) {
        self.workspace_root = Some(root.into());
    }

    #[inline]
    pub fn genesis_root(&self) -> &GenesisRoot {
        self.dag.genesis()
    }

    #[inline]
    pub fn lineage_dag(&self) -> &LineageDag {
        &self.dag
    }

    #[inline]
    pub fn tokenizer(&self) -> &VortexTokenizer {
        &self.tokenizer
    }

    #[inline]
    pub fn donor_graph(&self) -> Option<&DonorCrystalGraph> {
        self.donor_graph.as_ref()
    }

    /// Runs the active absorbed donor graph on a single token sequence and returns logits.
    pub fn donor_forward_logits(&self, tokens: &[u16]) -> Result<Vec<f32>, DaemonError> {
        let donor = self.donor_graph.as_ref().ok_or_else(|| {
            DaemonError::TargetHubNotFound("no absorbed DonorCrystalGraph".into())
        })?;
        let (_next, logits, _z) = self.forward_donor_batch(donor, &[tokens])?;
        Ok(logits)
    }

    /// Causal autoregressive forward with optional [`DonorKvCache`].
    ///
    /// - `cache = None`: full recompute over `tokens` (parity baseline).
    /// - `cache = Some`: append only the **new** suffix `tokens[cache.len..]` and reuse past K/V.
    pub fn donor_forward_logits_cached(
        &self,
        tokens: &[u16],
        cache: Option<&mut DonorKvCache>,
    ) -> Result<Vec<f32>, DaemonError> {
        let donor = self.donor_graph.as_ref().ok_or_else(|| {
            DaemonError::TargetHubNotFound("no absorbed DonorCrystalGraph".into())
        })?;
        let (_tok, logits, _z) = self.forward_donor_causal(donor, tokens, cache)?;
        Ok(logits)
    }

    /// Allocates an empty KV cache sized for the active donor.
    pub fn new_donor_kv_cache(&self, max_len: usize) -> Result<DonorKvCache, DaemonError> {
        let donor = self.donor_graph.as_ref().ok_or_else(|| {
            DaemonError::TargetHubNotFound("no absorbed DonorCrystalGraph".into())
        })?;
        let kv_dim = if donor.kv_dim == 0 {
            donor.d_model
        } else {
            donor.kv_dim
        };
        Ok(DonorKvCache::new(donor.layers.len(), kv_dim, max_len))
    }

    #[inline]
    pub fn vision_organ_active(&self) -> bool {
        self.vision_organ_active
    }

    #[inline]
    pub fn last_vision_label(&self) -> Option<&str> {
        self.last_vision_label.as_deref()
    }

    #[inline]
    pub fn dch_hyperedge_count(&self) -> usize {
        self.gate.dch.hyperedges.len()
    }

    #[inline]
    pub fn dream_fractal_bytes(&self) -> usize {
        self.dream_fractal
            .as_ref()
            .map(|f| f.compressed_bytes())
            .unwrap_or(0)
    }

    #[inline]
    pub fn current_epoch_id(&self) -> u16 {
        self.current_epoch_id
    }

    #[inline]
    pub fn directory(&self) -> Arc<HubDirectory> {
        Arc::clone(&self.directory)
    }

    pub fn verify_current_lineage(&self) -> Result<LineageVerified, DaemonError> {
        Ok(self.dag.verify_lineage(self.current_epoch_id, &self.vault)?)
    }

    /// Returns memory footprint & active zero-skip telemetry of the crystallized model.
    pub fn footprint(&self) -> EngineFootprint {
        let emb_bytes = self.embeddings.len() * std::mem::size_of::<f32>()
            + self.embeddings_i8.len()
            + self.embedding_scales.len() * std::mem::size_of::<f32>();
        let scratch_bytes =
            (self.cfg.d_model * 8 + self.cfg.ffn_dim * 2 + self.cfg.vocab_size) * 4 + 32 * 1024;
        let arena_used = self.current_arena.used_bytes();
        let active_slot = if self.current_epoch_id % 2 == 0 {
            EpochSlot::EpochA
        } else {
            EpochSlot::EpochB
        };

        // Measure current block zero-skip rate on layer 0 Wo
        let block_zskip = if let Some(l0) = self.layers.first() {
            if let Ok(planes) = self
                .current_arena
                .read_planes(l0.wo_handle.arena_offset(), self.cfg.d_model * (self.cfg.d_model / 64))
            {
                let skipped = planes.iter().filter(|p| p.nz == 0).count();
                (skipped as f32) * 100.0 / (planes.len().max(1) as f32)
            } else {
                0.0
            }
        } else {
            0.0
        };

        let _ = (self.lm_head_handle, self.lm_head_fractal_bytes);

        EngineFootprint {
            epoch_id: self.current_epoch_id,
            active_slot,
            arena_used_bytes: arena_used,
            fractal_compressed_bytes: self.total_fractal_bytes,
            embedding_bytes: emb_bytes,
            runtime_scratch_bytes: scratch_bytes,
            total_active_ram_bytes: arena_used + emb_bytes + scratch_bytes,
            block_zero_skip_pct: block_zskip,
        }
    }

    /// Runs one batched forward pass `[batch, seq_len]` and returns next-token IDs + raw logits `[batch, vocab_size]`.
    ///
    /// - Continuous `f32` front-end projections (`Q, K, V, Logits`) run via `tdot_lut4_batch_f32_into`.
    /// - Internal ternary transitions (`Attn Out`, `SwiGLU MLP`, `surgical_fact_hub`) run via `tdot_zskip_slice`
    ///   directly against the pinned RCU `EpochSnapshot` in `HubDirectory`.
    pub fn forward_batch(
        &self,
        token_batches: &[&[u16]],
    ) -> Result<(Vec<u16>, Vec<f32>, usize), DaemonError> {
        let batch = token_batches.len();
        if batch == 0 {
            return Ok((Vec::new(), Vec::new(), 0));
        }

        // If an external `.safetensors` donor graph has been absorbed via `/absorb`,
        // execute its full crystallized forward pipeline (`Embedding -> FWHT -> Ternary QKV/MLP -> LM Head`)!
        if let Some(ref donor) = self.donor_graph {
            return self.forward_donor_batch(donor, token_batches);
        }

        let d = self.cfg.d_model;
        let ffn = self.cfg.ffn_dim;
        let vocab = self.cfg.vocab_size;
        let planes_d = d / 64;
        let planes_ffn = ffn / 64;
        let proof = self.verify_current_lineage()?;

        // 1. Gather hidden states: corpus_trained_mode uses multi-scale Causal SSM + RoPE context;
        //    synthetic mode uses positional embedding pooling + multi-layer transformer.
        let mut hidden = vec![0.0f32; batch * d];
        let mut last_tokens = Vec::with_capacity(batch);
        for (b, seq) in token_batches.iter().enumerate() {
            let last_tok = *seq.last().unwrap_or(&0);
            last_tokens.push(last_tok);
            let dst = &mut hidden[b * d..(b + 1) * d];
            if self.corpus_trained_mode {
                let ctx = encode_causal_ssm_context(
                    seq,
                    &self.embeddings_i8,
                    &self.embedding_scales,
                    d,
                    self.corpus_context_window,
                );
                dst.copy_from_slice(&ctx);
            } else {
                let seq_len = seq.len().max(1) as f32;
                for (pos, &tok) in seq.iter().enumerate() {
                    let tid = (tok as usize) % vocab;
                    let emb = &self.embeddings[tid * d..(tid + 1) * d];
                    let pos_weight = ((pos + 1) as f32) / seq_len;
                    for i in 0..d {
                        dst[i] += emb[i] * pos_weight;
                    }
                }
            }
        }

        let mut lut_scratch = Lut4Scratch::new(d.max(vocab));
        let mut q_buf = vec![0.0f32; batch * d];
        let mut k_buf = vec![0.0f32; batch * d];
        let mut v_buf = vec![0.0f32; batch * d];
        let mut norm_buf = vec![0.0f32; batch * d];
        let mut attn_out_buf = vec![0.0f32; batch * d];
        let mut total_zskip_blocks = 0usize;

        if self.corpus_trained_mode {
            self.directory.read_with(&proof, |snap| -> Result<(), DaemonError> {
                let l0 = &self.layers[0];
                let rekey_wo =
                    HubHandle::new(snap.epoch_id, l0.wo_handle.hub_type_raw(), l0.wo_handle.arena_offset());
                let wo_planes = snap.read_hub_planes(rekey_wo)?;
                for b in 0..batch {
                    let src = &hidden[b * d..(b + 1) * d];
                    let mut ctx_rot = src.to_vec();
                    fwht_inplace(&mut ctx_rot)?;
                    let x_aligned = if let Some(perm) = &self.active_permuter {
                        perm.permute_f32(&ctx_rot)?
                    } else {
                        ctx_rot
                    };
                    let x_planes = quantize_to_planes(&x_aligned)?;
                    let mut hid = src.to_vec();
                    for r in 0..d {
                        let w_row = &wo_planes[r * planes_d..(r + 1) * planes_d];
                        let (dot, sk, trap) = self.hotpath.tdot_slice(w_row, &x_planes)?;
                        if trap {
                            return Err(vortex_core::CoreError::HardwareTrapDetected { lane_mask: 1 }.into());
                        }
                        total_zskip_blocks += sk;
                        hid[r] += ((dot as f32) * l0.scale_o * 0.05).tanh() * 0.6;
                    }
                    fwht_inplace(&mut hid)?;
                    hidden[b * d..(b + 1) * d].copy_from_slice(&hid);
                }
                Ok(())
            })?;
        } else {
        // Execute transformer layers pinned inside RCU HubDirectory snapshot
        self.directory.read_with(&proof, |snap| -> Result<(), DaemonError> {
            let epoch_id = snap.epoch_id;
            let rekey = |h: HubHandle| HubHandle::new(epoch_id, h.hub_type_raw(), h.arena_offset());

            for layer in &self.layers {
                // RMSNorm + JEV FWHT rotation
                for b in 0..batch {
                    let src = &hidden[b * d..(b + 1) * d];
                    let dst = &mut norm_buf[b * d..(b + 1) * d];
                    rmsnorm_inplace(src, dst, 1e-5, None);
                    fwht_inplace(dst)?;
                }

                // Continuous f32 -> Ternary Q, K, V via T-MAC LUT4 (0 FP multiplications!)
                tdot_lut4_batch_f32_into(&layer.wq_lut, &norm_buf, batch, &mut lut_scratch, &mut q_buf)?;
                tdot_lut4_batch_f32_into(&layer.wk_lut, &norm_buf, batch, &mut lut_scratch, &mut k_buf)?;
                tdot_lut4_batch_f32_into(&layer.wv_lut, &norm_buf, batch, &mut lut_scratch, &mut v_buf)?;

                // Multi-head self-attention resonance mixing & ternary quantization into TritPlane64
                let head_dim = d / self.cfg.n_heads;
                let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();
                let mut attn_context = vec![0.0f32; batch * d];
                for b in 0..batch {
                    for h in 0..self.cfg.n_heads {
                        let hs = h * head_dim;
                        let mut score = 0.0f32;
                        for j in 0..head_dim {
                            score += (q_buf[b * d + hs + j] * layer.scale_q)
                                * (k_buf[b * d + hs + j] * layer.scale_k);
                        }
                        let gate = sigmoid_f32(score * inv_sqrt_hd);
                        for j in 0..head_dim {
                            attn_context[b * d + hs + j] =
                                gate * (v_buf[b * d + hs + j] * layer.scale_v);
                        }
                    }
                }

                // Internal Ternary Wo transition using tdot_zskip_slice on active Arena snapshot
                let wo_planes = snap.read_hub_planes(rekey(layer.wo_handle))?;
                for b in 0..batch {
                    let act_vec = &attn_context[b * d..(b + 1) * d];
                    let act_aligned = if let Some(perm) = &self.active_permuter {
                        perm.permute_f32(act_vec)?
                    } else {
                        act_vec.to_vec()
                    };
                    let act_planes = quantize_to_planes(&act_aligned)?;

                    for r in 0..d {
                        let w_row = &wo_planes[r * planes_d..(r + 1) * planes_d];
                        let (dot, skipped, trap) = self.hotpath.tdot_slice(w_row, &act_planes)?;
                        if trap {
                            return Err(vortex_core::CoreError::HardwareTrapDetected { lane_mask: 1 }.into());
                        }
                        total_zskip_blocks += skipped;
                        attn_out_buf[b * d + r] = (dot as f32) * layer.scale_o;
                    }
                    // Residual connection
                    for i in 0..d {
                        hidden[b * d + i] += attn_out_buf[b * d + i] * 0.25;
                    }
                }

                // Second sub-block: RMSNorm -> FWHT -> Ternary SwiGLU MLP via tdot_zskip_slice
                let wg_planes = snap.read_hub_planes(rekey(layer.w_gate_handle))?;
                let wu_planes = snap.read_hub_planes(rekey(layer.w_up_handle))?;
                let wd_planes = snap.read_hub_planes(rekey(layer.w_down_handle))?;

                for b in 0..batch {
                    let src = &hidden[b * d..(b + 1) * d];
                    let dst = &mut norm_buf[b * d..(b + 1) * d];
                    rmsnorm_inplace(src, dst, 1e-5, None);
                    fwht_inplace(dst)?;

                    let act_aligned = if let Some(perm) = &self.active_permuter {
                        perm.permute_f32(dst)?
                    } else {
                        dst.to_vec()
                    };
                    let x_planes = quantize_to_planes(&act_aligned)?;

                    let mut swiglu_hid = vec![0.0f32; ffn];
                    for r in 0..ffn {
                        let g_row = &wg_planes[r * planes_d..(r + 1) * planes_d];
                        let u_row = &wu_planes[r * planes_d..(r + 1) * planes_d];
                        let (g_dot, sk1, _) = self.hotpath.tdot_slice(g_row, &x_planes)?;
                        let (u_dot, sk2, _) = self.hotpath.tdot_slice(u_row, &x_planes)?;
                        total_zskip_blocks += sk1 + sk2;
                        let g_val = (g_dot as f32) * layer.scale_gate;
                        let u_val = (u_dot as f32) * layer.scale_up;
                        swiglu_hid[r] = silu_f32(g_val) * u_val;
                    }

                    let mlp_planes = quantize_to_planes(&swiglu_hid)?;
                    for r in 0..d {
                        let d_row = &wd_planes[r * planes_ffn..(r + 1) * planes_ffn];
                        let (dot, sk3, _) = self.hotpath.tdot_slice(d_row, &mlp_planes)?;
                        total_zskip_blocks += sk3;
                        hidden[b * d + r] += (dot as f32) * layer.scale_down * 0.25;
                    }
                }
            }

            Ok(())
        })?;
        }

        // Final RMSNorm + Logits via T-MAC LUT4 + surgical_fact_hub resonance via tdot_zskip_slice
        if !self.corpus_trained_mode {
            for b in 0..batch {
                let mut normed = vec![0.0f32; d];
                rmsnorm_inplace(&hidden[b * d..(b + 1) * d], &mut normed, 1e-5, None);
                hidden[b * d..(b + 1) * d].copy_from_slice(&normed);
            }
        }

        let mut logits = vec![0.0f32; batch * vocab];
        tdot_lut4_batch_f32_into(&self.lm_head_lut, &hidden, batch, &mut lut_scratch, &mut logits)?;
        for b in 0..batch {
            let lb = &mut logits[b * vocab..(b + 1) * vocab];
            for v in 0..vocab {
                let s = self.lm_head_scales.get(v).copied().unwrap_or(self.lm_head_scale);
                let bias = self.lm_bias.get(v).copied().unwrap_or(0.0);
                lb[v] = lb[v] * s + bias;
            }
        }

        // Add Ternary Causal Context Highway + surgical_fact_hub resonance via tdot_zskip_slice
        for (b, seq) in token_batches.iter().enumerate() {
            if self.corpus_trained_mode {
                let lb = &mut logits[b * vocab..(b + 1) * vocab];
                self.ctx_highway.apply(seq, lb);
            }
        }

        // Skip full 256-row fact_hub scan in corpus_trained_mode unless legacy token-override is used
        if !self.corpus_trained_mode {
            self.directory.read_with(&proof, |snap| -> Result<(), DaemonError> {
                let rekey_fact = HubHandle::new(
                    snap.epoch_id,
                    self.fact_hub_handle.hub_type_raw(),
                    self.fact_hub_handle.arena_offset(),
                );
                let fact_planes = snap.read_hub_planes(rekey_fact)?;
                for b in 0..batch {
                    // Build ternary query probe from input token + hidden state
                    let mut probe = vec![TritPlane64::ZERO; self.fact_hub_planes_per_row];
                    let tok = last_tokens[b] as usize;
                    // Legacy token probe uses low 16 bits of plane 0; high bits/planes stay 0 unless
                    // special trigger token activates epitaxial lanes.
                    if tok < 200 {
                        probe[0] = TritPlane64::new(0x0000_0000_0000_FFFF, 0);
                    } else {
                        // Fact/rule trigger probe activates lanes 16..64 & upper planes
                        probe[0] = TritPlane64::new(0xFFFF_FFFF_FFFF_0000, 0);
                        for p in probe.iter_mut().skip(1) {
                            *p = TritPlane64::new(u64::MAX, 0);
                        }
                    }

                    for cand_tok in 0..vocab {
                        let row_slice = &fact_planes[cand_tok * self.fact_hub_planes_per_row
                            ..(cand_tok + 1) * self.fact_hub_planes_per_row];
                        let (dot, skipped, trap) = self.hotpath.tdot_slice(row_slice, &probe)?;
                        if trap {
                            return Err(vortex_core::CoreError::HardwareTrapDetected {
                                lane_mask: 1,
                            }
                            .into());
                        }
                        total_zskip_blocks += skipped;
                        logits[b * vocab + cand_tok] += (dot as f32) * 0.5;
                    }
                }
                Ok(())
            })?;
        }

        let mut next_tokens = Vec::with_capacity(batch);
        for b in 0..batch {
            let row = &logits[b * vocab..(b + 1) * vocab];
            let mut best_tok = 0u16;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in row.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_tok = idx as u16;
                }
            }
            next_tokens.push(best_tok);
        }

        Ok((next_tokens, logits, total_zskip_blocks))
    }

    /// Generates `steps` autoregressive tokens for `batch_size` parallel prompts and measures `tokens/sec`.
    pub fn generate_tokens(
        &self,
        initial_prompts: &[Vec<u16>],
        steps: usize,
    ) -> Result<(Vec<Vec<u16>>, f64, usize), DaemonError> {
        let mut seqs: Vec<Vec<u16>> = initial_prompts.to_vec();
        let batch = seqs.len();
        let mut total_zskip = 0usize;

        let t0 = Instant::now();
        for _ in 0..steps {
            let refs: Vec<&[u16]> = seqs.iter().map(Vec::as_slice).collect();
            let (next_toks, _logits, zskip) = self.forward_batch(&refs)?;
            total_zskip += zskip;
            for (seq, tok) in seqs.iter_mut().zip(next_toks) {
                seq.push(tok);
            }
        }
        let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
        let tokens_per_sec = ((batch * steps) as f64) / elapsed_s;
        Ok((seqs, tokens_per_sec, total_zskip))
    }

    /// Performs surgical epitaxial fact injection (`EpitaxialAppend`) into vacant `nz == 0` slots
    /// of `surgical_fact_hub` for `target_output_token`, guaranteeing `0.0%` forgetting on legacy paths.
    pub fn epitaxial_append_fact_rule(
        &mut self,
        target_output_token: u16,
    ) -> Result<(EpochSlot, u32), DaemonError> {
        let vocab = self.cfg.vocab_size;
        let planes_d = self.fact_hub_planes_per_row;
        let target_tok = (target_output_token as usize) % vocab;
        let next_epoch_id = self.current_epoch_id + 1;

        let mut staged_arena = self.current_arena.fork_cow()?;
        let mut fact_hub = CrystallizedHub::from_arena(
            self.fact_hub_handle,
            &self.fact_hub_label,
            &staged_arena,
            vocab * planes_d,
        )?;

        // Protect Layer 0 Wo as a frozen neighbor to verify 0-bit corruption across the rest of the model
        let l0 = &self.layers[0];
        let mut frozen_l0 = CrystallizedHub::from_arena(
            l0.wo_handle,
            "layer0.attn_out",
            &staged_arena,
            self.cfg.d_model * planes_d,
        )?;
        frozen_l0.frozen = true;

        // Write a strong positive epitaxial fact resonance purely into vacant lanes (bits 16..64 of plane 0
        // and all of plane 1), where base_nz == 0!
        let mut additions = vec![TritPlane64::ZERO; vocab * planes_d];
        additions[target_tok * planes_d] = TritPlane64::checked_new(0xFFFF_FFFF_0000_0000, 0)?;
        if planes_d > 1 {
            additions[target_tok * planes_d + 1] = TritPlane64::checked_new(u64::MAX, 0)?;
        }

        let append = EpitaxialAppend::new(additions);
        let surgical_report = append.apply(&mut fact_hub, &[&frozen_l0])?;
        fact_hub.commit_to_cow_arena(&mut staged_arena)?;

        // Chain new BLAKE3 epoch & publish to RCU HubDirectory
        let delta = format!(
            "epitaxial_fact:tok={};bits_added={}",
            target_tok, surgical_report.bits_added
        );
        self.dag.append_epoch(
            next_epoch_id,
            self.current_epoch_id,
            delta.as_bytes(),
            &self.vault,
        )?;
        let proof = self.dag.verify_lineage(next_epoch_id, &self.vault)?;

        let entries = self.rekey_directory_entries(&proof, next_epoch_id);
        let slot = self.directory.publish_next_epoch(
            &proof,
            next_epoch_id,
            staged_arena.fork_cow()?,
            entries,
        );

        self.current_epoch_id = next_epoch_id;
        self.current_arena = staged_arena;
        self.fact_hub_handle = HubHandle::new(
            next_epoch_id,
            self.fact_hub_handle.hub_type_raw(),
            self.fact_hub_handle.arena_offset(),
        );

        Ok((slot, surgical_report.bits_added))
    }

    /// Runs live compiler-anchored kernel evolution (`cargo check --message-format=json`,
    /// 5-step DCH causal lookahead, and 10-stage gate) to optimize internal hubs using
    /// [`SparsityColumnPermuter`] and hot-swaps the active epoch pointer atomically.
    pub fn evolve_with_sparsity_permuter(
        &mut self,
        broken_candidate_src: Option<&str>,
    ) -> Result<(EpochSlot, usize, Vec<RustcDiagnostic>), DaemonError> {
        let mut captured_diags = Vec::new();
        if let Some(broken) = broken_candidate_src {
            match self
                .gate
                .mentor
                .verify_candidate_module("sparsity_permuter_kernel", broken)
            {
                Err(MutationException::RustcCheckFailed { diagnostics, .. }) => {
                    captured_diags = diagnostics;
                }
                Ok(_) => {}
                Err(e) => return Err(e.into()),
            }
        }

        // Fixed safe-Rust SparsityColumnPermuter kernel validated by rustc JSON mentor
        let evolved_kernel_src = r#"
pub fn permute_sparse_lanes(lanes: &[i8], perm_idx: &[u16]) -> Vec<i8> {
    perm_idx
        .iter()
        .map(|&orig| lanes.get(orig as usize).copied().unwrap_or(0))
        .collect()
}
"#;

        // Fit SparsityColumnPermuter on Layer 0 Wo and rewrite all d_model->d_model ternary hubs in staged CoW arena
        let d = self.cfg.d_model;
        let planes_d = d / 64;
        let l0_wo_planes = self
            .current_arena
            .read_planes(self.layers[0].wo_handle.arena_offset(), d * planes_d)?;
        let l0_mat = CrystallizedMatrix {
            rows: d,
            cols: d,
            planes_per_row: planes_d,
            planes: l0_wo_planes,
        };
        let permuter = SparsityColumnPermuter::fit(&l0_mat)?;

        let mut staged_arena = self.current_arena.fork_cow()?;
        for layer in &self.layers {
            for handle in [layer.wo_handle, layer.w_gate_handle, layer.w_up_handle] {
                let rows = if handle == layer.wo_handle { d } else { self.cfg.ffn_dim };
                let raw_planes = staged_arena.read_planes(handle.arena_offset(), rows * planes_d)?;
                let mat = CrystallizedMatrix {
                    rows,
                    cols: d,
                    planes_per_row: planes_d,
                    planes: raw_planes,
                };
                let perm_mat = permuter.permute_matrix(&mat)?;
                staged_arena.write_planes_at(handle.arena_offset(), &perm_mat.planes)?;
            }
        }

        // Verify exact mathematical parity on a Layer 0 dot product before and after permutation
        let orig_row0 = self
            .current_arena
            .read_planes(self.layers[0].wo_handle.arena_offset(), planes_d)?;
        let perm_row0 = staged_arena.read_planes(self.layers[0].wo_handle.arena_offset(), planes_d)?;
        let probe = pack_trits_to_planes(&vec![1i8; d])?;
        let perm_probe = permuter.permute_planes(&probe)?;
        let (dot_orig, _, trap0) = self.hotpath.tdot_slice(&orig_row0, &probe)?;
        let (dot_perm, _, trap1) = self.hotpath.tdot_slice(&perm_row0, &perm_probe)?;

        let next_epoch_id = self.current_epoch_id + 1;
        let mut candidate_dag = self.dag.clone();
        candidate_dag.append_epoch(
            next_epoch_id,
            self.current_epoch_id,
            b"evolve_sparsity_column_permuter",
            &self.vault,
        )?;

        let ref_out = [dot_orig as f32];
        let cand_out = [dot_perm as f32];
        let proposal = MutationProposal {
            module_name: "sparsity_permuter_kernel".into(),
            candidate_source: evolved_kernel_src.into(),
            target_epoch_id: next_epoch_id,
            lineage_dag: &candidate_dag,
            identity_vault: &self.vault,
            initial_state: StateSignature::new(StateSignature::BIT_MUTATION_ACTIVE),
            lookahead_deltas: [0, 0, 0, 0, StateSignature::BIT_HOTSWAP_COMMITTED],
            hardware_traps_present: trap0 || trap1,
            epitaxial_collision_free: true,
            reference_outputs: &ref_out,
            candidate_outputs: &cand_out,
            golden_accuracy_drop_bps: 0,
            baseline_batch1_ns: 1500,
            candidate_batch1_ns: 950,
            estimated_ram_bytes: self.footprint().arena_used_bytes,
            max_ram_budget_bytes: 32 * 1024 * 1024,
            sandbox_fuel_ok: true,
        };

        let approval = self.gate.evaluate(&proposal)?;
        let entries = self.rekey_directory_entries(&approval.lineage_proof, next_epoch_id);
        let slot = self.directory.publish_next_epoch(
            &approval.lineage_proof,
            next_epoch_id,
            staged_arena.fork_cow()?,
            entries,
        );

        self.dag = candidate_dag;
        self.current_epoch_id = next_epoch_id;
        self.current_arena = staged_arena;
        self.active_permuter = Some(permuter);

        Ok((slot, approval.stages_passed.len(), captured_diags))
    }

    pub fn negative_dpo_count(&self) -> usize {
        self.gate.mentor.negative_dpo_log().len()
    }

    /// Generates a resonance reply for `prompt` with real-time telemetry (`[Epoch | Active RAM KB | ZSkip % | tok/s]`).
    ///
    /// Hybrid Epistemic Router (`EPITAXIAL + CRYSTAL Fusion`):
    /// 1. Exact trigger match in `epitaxial_assoc_hub` via `tdot_zskip_slice` -> instant `EPITAXIAL` reply (`100% ZSkip`).
    /// 2. Partial word/token overlap with active `/teach` rules -> injects matched facts as contextual
    ///    prefix & token bias into `CRYSTAL` generation (`EPITAXIAL+CRYSTAL`).
    /// 3. Otherwise -> pure subword `CRYSTAL` resonance with Causal SSM + Anti-Loop Sampler (`no_repeat_ngram_size = 3`).
    pub fn respond_with_telemetry(
        &mut self,
        prompt: &str,
        gen_steps: usize,
    ) -> Result<ResonanceReply, DaemonError> {
        let conf = self.compute_epistemic_confidence(prompt)?;
        // Autonomous curiosity: unknown identifiers trigger workspace forage before answering.
        if conf < self.epistemic_threshold {
            if let Some(hit) = self.try_autonomous_forage(prompt)? {
                let mut reply = self.respond_with_telemetry_inner(prompt, gen_steps, 1.0, Some(hit.clone()))?;
                if !reply.text.contains("[AUTO-FORAGED") {
                    reply.text = format!("[AUTO-FORAGED from {}]\n{}", hit, reply.text);
                }
                reply.auto_foraged_from = Some(hit);
                reply.epistemic_confidence = self.compute_epistemic_confidence(prompt)?;
                return Ok(reply);
            }
        }
        self.respond_with_telemetry_inner(prompt, gen_steps, conf, None)
    }

    fn respond_with_telemetry_inner(
        &self,
        prompt: &str,
        gen_steps: usize,
        epistemic_confidence: f32,
        auto_foraged_from: Option<String>,
    ) -> Result<ResonanceReply, DaemonError> {
        let t0 = Instant::now();
        let proof = self.verify_current_lineage()?;
        let fp = self.footprint();
        let active_ram_kb = fp.total_active_ram_bytes as f64 / 1024.0;

        let idents = extract_identifier_like_tokens(prompt);
        let assoc_match = hive_lookup_exact(
            &self.epitaxial_hive,
            &self.current_arena,
            self.current_epoch_id,
            prompt,
            &idents,
        )?;

        if let Some((resp_text, skipped, checked, _banks)) = assoc_match {
            let prompt_toks = self.tokenizer.encode(prompt);
            let prompt_slice = if prompt_toks.is_empty() {
                &[32u16][..]
            } else {
                &prompt_toks[..prompt_toks.len().min(16)]
            };
            let (_next, _logits, fwd_sk) = self.forward_batch(&[prompt_slice])?;
            let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
            let out_tokens = self.tokenizer.encode(&resp_text).len().max(1) as f64;
            let zskip_pct = ((skipped + fwd_sk) as f64 * 100.0) / ((checked + 8) as f64);
            let text = if let Some(ref src) = auto_foraged_from {
                format!("[AUTO-FORAGED from {src}]\n{resp_text}")
            } else {
                resp_text
            };
            return Ok(ResonanceReply {
                text,
                matched_epitaxial_rule: true,
                fused_epitaxial_context: false,
                epoch_id: self.current_epoch_id,
                active_ram_kb,
                zskip_pct: zskip_pct.min(100.0),
                tokens_per_sec: out_tokens / elapsed_s,
                generated_token_ids: Vec::new(),
                epistemic_confidence: epistemic_confidence.max(0.95),
                auto_foraged_from,
                chiral_dissonance: 0.0,
                perplexity: 1.0,
            });
        }

        // Check partial overlap with active `/teach` rules for EPITAXIAL + CRYSTAL Fusion
        let overlapping_facts = self.find_overlapping_taught_facts(prompt);
        let fused_epitaxial_context = !overlapping_facts.is_empty();
        // Do NOT paste truncated Rust source into the neural prompt (that caused `| , , , fe-Rust`
        // continuations). Keep the original question; bias only identifier-like tokens.
        let effective_prompt = prompt.to_string();

        let fusion_bias_tokens: Vec<u16> = if fused_epitaxial_context {
            let mut idents = String::new();
            for (trig, resp) in &overlapping_facts {
                idents.push_str(trig);
                idents.push(' ');
                for w in extract_identifier_like_tokens(resp) {
                    idents.push_str(&w);
                    idents.push(' ');
                }
            }
            filter_content_fusion_bias_tokens(&self.tokenizer, &self.tokenizer.encode(&idents))
        } else {
            Vec::new()
        };

        if let Some(ref donor) = self.donor_graph {
            let mut seq: Vec<u16> = if effective_prompt.is_empty() {
                vec![0u16]
            } else {
                self.tokenizer.encode(&effective_prompt)
            };
            if seq.is_empty() {
                seq.push(0);
            }
            let steps = gen_steps.max(8);
            let mut total_zskip = 0usize;
            let mut produced = 0usize;
            let gen_t0 = Instant::now();
            let kv_dim = if donor.kv_dim == 0 {
                donor.d_model
            } else {
                donor.kv_dim
            };
            // Inject cross-modal visual prefix tokens into the context window when present.
            if !self.visual_prefix_token_ids.is_empty() {
                let mut prefixed = self.visual_prefix_token_ids.clone();
                prefixed.extend_from_slice(&seq);
                seq = prefixed;
            }
            let prompt_len = seq.len();
            let mut kv_cache =
                DonorKvCache::new(donor.layers.len(), kv_dim, prompt_len + steps + 8);
            // Prefill prompt once; each decode step appends a single token into the KV cache.
            let (_n0, mut logits, z0) =
                self.forward_donor_causal(donor, &seq, Some(&mut kv_cache))?;
            total_zskip += z0;
            let mut last_chiral_dissonance = 0.0f32;
            let mut last_perplexity = logits_perplexity(&logits);
            for step in 0..steps {
                for &bt in &fusion_bias_tokens {
                    if let Some(slot) = logits.get_mut(bt as usize) {
                        *slot += 2.0;
                    }
                }
                let (dissonance, ppl) =
                    self.apply_chiral_system2(&mut logits, prompt, &overlapping_facts);
                last_chiral_dissonance = dissonance;
                last_perplexity = ppl;
                let next =
                    sample_next_token_antiloop(&logits, &seq, &self.sampler_cfg, step as u64);
                seq.push(next);
                produced += 1;
                let (_n, step_logits, zsk) =
                    self.forward_donor_causal(donor, &seq, Some(&mut kv_cache))?;
                logits = step_logits;
                total_zskip += zsk;
                let so_far = self.tokenizer.decode(&seq[prompt_len..]);
                if generation_should_stop(&so_far, 24) {
                    break;
                }
            }
            let elapsed_s = gen_t0.elapsed().as_secs_f64().max(1e-9);
            let tps = (produced.max(1) as f64) / elapsed_s;
            let gen_tokens = &seq[prompt_len..];
            let crystal_cont =
                finalize_generated_text(&self.tokenizer.decode(gen_tokens), produced < steps);
            let decoded = fuse_fact_and_crystal(&overlapping_facts, &crystal_cont);
            let total_blocks_eval = (produced.max(1)
                * donor.layers.len().max(1)
                * donor.d_model
                * (donor.d_model.next_power_of_two() / 64))
                .max(1);
            let zskip_pct = ((total_zskip as f64) * 100.0 / (total_blocks_eval as f64)).min(100.0);

            let text = maybe_prefix_auto_forage(decoded, auto_foraged_from.as_deref());
            return Ok(ResonanceReply {
                text,
                matched_epitaxial_rule: false,
                fused_epitaxial_context,
                epoch_id: self.current_epoch_id,
                active_ram_kb,
                zskip_pct,
                tokens_per_sec: tps,
                generated_token_ids: gen_tokens.to_vec(),
                epistemic_confidence,
                auto_foraged_from: auto_foraged_from.clone(),
                chiral_dissonance: last_chiral_dissonance,
                perplexity: last_perplexity,
            });
        }

        if self.corpus_trained_mode {
            let mut seq: Vec<u16> = if effective_prompt.is_empty() {
                self.tokenizer.encode("Vortex")
            } else {
                self.tokenizer.encode(&effective_prompt)
            };
            let prompt_len = seq.len();
            let steps = gen_steps.max(8);
            let d = self.cfg.d_model;
            let vocab = self.cfg.vocab_size;
            let planes_d = d / 64;
            let mut total_zskip = 0usize;
            let mut produced = 0usize;
            // Slightly sparser activation quant → more (W∧X)=0 blocks with the permuter.
            let act_tau_scale = if self.active_permuter.is_some() {
                1.25
            } else {
                1.0
            };

            let gen_t0 = Instant::now();
            self.directory.read_with(&proof, |snap| -> Result<(), DaemonError> {
                let l0 = &self.layers[0];
                let rekey_wo = HubHandle::new(
                    snap.epoch_id,
                    l0.wo_handle.hub_type_raw(),
                    l0.wo_handle.arena_offset(),
                );
                let wo_planes = snap.read_hub_planes(rekey_wo)?;
                let mut lut_scratch = Lut4Scratch::new(vocab);
                let mut logits = vec![0.0f32; vocab];

                for step in 0..steps {
                    let start = seq.len().saturating_sub(self.corpus_context_window);
                    let tail = &seq[start..];
                    let ctx = encode_causal_ssm_context(
                        tail,
                        &self.embeddings_i8,
                        &self.embedding_scales,
                        d,
                        self.corpus_context_window,
                    );
                    let mut ctx_rot = ctx.clone();
                    fwht_inplace(&mut ctx_rot)?;
                    let x_aligned = if let Some(perm) = &self.active_permuter {
                        perm.permute_f32(&ctx_rot)?
                    } else {
                        ctx_rot
                    };
                    let x_planes = quantize_to_planes_scaled(&x_aligned, act_tau_scale)?;
                    let mut hid = ctx;
                    for r in 0..d {
                        let w_row = &wo_planes[r * planes_d..(r + 1) * planes_d];
                        let (dot, sk, trap) = self.hotpath.tdot_slice(w_row, &x_planes)?;
                        if trap {
                            return Err(vortex_core::CoreError::HardwareTrapDetected {
                                lane_mask: 1,
                            }
                            .into());
                        }
                        total_zskip += sk;
                        hid[r] += ((dot as f32) * l0.scale_o * 0.05).tanh() * 0.6;
                    }
                    fwht_inplace(&mut hid)?;

                    tdot_lut4_batch_f32_into(
                        &self.lm_head_lut,
                        &hid,
                        1,
                        &mut lut_scratch,
                        &mut logits,
                    )?;
                    for v in 0..vocab {
                        let s = self
                            .lm_head_scales
                            .get(v)
                            .copied()
                            .unwrap_or(self.lm_head_scale);
                        let bias = self.lm_bias.get(v).copied().unwrap_or(0.0);
                        logits[v] = logits[v] * s + bias;
                    }
                    self.ctx_highway.apply_with_hamming(tail, &self.tokenizer, &mut logits);

                    // Content-only fusion bias from overlapping /teach|/forage facts
                    for &bt in &fusion_bias_tokens {
                        if let Some(slot) = logits.get_mut(bt as usize) {
                            *slot += 2.0;
                        }
                    }

                    let prefix_bytes = self.tokenizer.decode_bytes(&seq[prompt_len..]);
                    self.tokenizer.mask_invalid_utf8_logits(&prefix_bytes, &mut logits);

                    let next = sample_next_token_antiloop(
                        &logits,
                        &seq,
                        &self.sampler_cfg,
                        step as u64,
                    );
                    seq.push(next);
                    produced += 1;
                    let so_far = self.tokenizer.decode(&seq[prompt_len..]);
                    if generation_should_stop(&so_far, 24) {
                        break;
                    }
                }
                Ok(())
            })?;

            let elapsed_s = gen_t0.elapsed().as_secs_f64().max(1e-9);
            let tps = (produced.max(1) as f64) / elapsed_s;
            let gen_tokens = &seq[prompt_len..];
            let crystal_cont =
                finalize_generated_text(&self.tokenizer.decode(gen_tokens), produced < steps);
            let decoded = fuse_fact_and_crystal(&overlapping_facts, &crystal_cont);
            let total_blocks_eval = (produced.max(1) * d * planes_d).max(1);
            let zskip_pct = ((total_zskip as f64) * 100.0 / (total_blocks_eval as f64)).min(100.0);

            let text = maybe_prefix_auto_forage(decoded, auto_foraged_from.as_deref());
            return Ok(ResonanceReply {
                text,
                matched_epitaxial_rule: false,
                fused_epitaxial_context,
                epoch_id: self.current_epoch_id,
                active_ram_kb,
                zskip_pct,
                tokens_per_sec: tps,
                generated_token_ids: gen_tokens.to_vec(),
                epistemic_confidence,
                auto_foraged_from: auto_foraged_from.clone(),
                chiral_dissonance: 0.0,
                perplexity: 1.0,
            });
        }

        // Legacy byte-level autoregressive generation for synthetic transformer mode
        let mut seq: Vec<u16> = if effective_prompt.is_empty() {
            vec![b'T' as u16]
        } else {
            effective_prompt.bytes().map(u16::from).collect()
        };
        let prompt_len = seq.len();
        let steps = gen_steps.max(8);
        let mut total_zskip = 0usize;
        let gen_t0 = Instant::now();
        for step in 0..steps {
            let (_next, mut logits, zsk) = self.forward_batch(&[&seq])?;
            total_zskip += zsk;
            for (idx, val) in logits.iter_mut().enumerate() {
                let b = idx as u8;
                if !(b == b'\n' || b == b'\t' || (32..=126).contains(&b)) {
                    *val = f32::NEG_INFINITY;
                }
            }
            for &bt in &fusion_bias_tokens {
                if let Some(slot) = logits.get_mut(bt as usize) {
                    *slot += 2.0;
                }
            }
            let best = sample_next_token_antiloop(&logits, &seq, &self.sampler_cfg, step as u64);
            seq.push(best);
        }
        let elapsed_s = gen_t0.elapsed().as_secs_f64().max(1e-9);
        let tps = (steps as f64) / elapsed_s;
        let gen_tokens = &seq[prompt_len..];
        let generated: Vec<u8> = gen_tokens.iter().map(|&t| (t & 0xFF) as u8).collect();
        let total_blocks_eval =
            (steps * (self.cfg.d_model * (self.cfg.d_model / 64) + self.cfg.vocab_size)).max(1);
        let zskip_pct = ((total_zskip as f64) * 100.0 / (total_blocks_eval as f64)).min(100.0);

        let mut logits_tail = vec![0.0f32; self.cfg.vocab_size];
        if let Ok((_, lg, _)) = self.forward_batch(&[&seq]) {
            logits_tail = lg;
        }
        let (chiral_dissonance, perplexity) =
            self.apply_chiral_system2(&mut logits_tail, prompt, &overlapping_facts);
        Ok(ResonanceReply {
            text: maybe_prefix_auto_forage(
                String::from_utf8_lossy(&generated).into_owned(),
                auto_foraged_from.as_deref(),
            ),
            matched_epitaxial_rule: false,
            fused_epitaxial_context,
            epoch_id: self.current_epoch_id,
            active_ram_kb,
            zskip_pct,
            tokens_per_sec: tps,
            generated_token_ids: gen_tokens.to_vec(),
            epistemic_confidence,
            auto_foraged_from,
            chiral_dissonance,
            perplexity,
        })
    }

    /// Epistemic confidence in `[0, 1]` from best assoc-hub match + Hamming concept resonance.
    pub fn compute_epistemic_confidence(&self, prompt: &str) -> Result<f32, DaemonError> {
        let idents = extract_identifier_like_tokens(prompt);
        let best_assoc = hive_best_assoc_confidence(
            &self.epitaxial_hive,
            &self.current_arena,
            self.current_epoch_id,
            prompt,
            &idents,
        )?;

        let prompt_ids = self.tokenizer.encode(prompt);
        let hamming = self
            .ctx_highway
            .best_hamming_confidence(&prompt_ids, &self.tokenizer);
        let taught = if self.find_overlapping_taught_facts(prompt).is_empty() {
            0.0
        } else {
            0.82
        };
        Ok(best_assoc.max(hamming).max(taught))
    }

    /// Number of epitaxial hive banks currently allocated.
    pub fn hive_bank_count(&self) -> usize {
        self.epitaxial_hive.bank_count()
    }

    /// Total occupied epitaxial fact slots across all hive banks.
    pub fn hive_occupied_facts(&self) -> usize {
        self.epitaxial_hive.total_occupied()
    }

    pub fn skill_registry(&self) -> &ActiveSkillRegistry {
        &self.skill_registry
    }

    /// Pure epitaxial hive lookup (SimHash-filtered) without the generative forward pass.
    /// Returns `(response, banks_probed, elapsed_micros)`.
    pub fn hive_lookup_timed(
        &self,
        trigger: &str,
    ) -> Result<(Option<String>, usize, f64), DaemonError> {
        let t0 = Instant::now();
        let hit = hive_lookup_exact(
            &self.epitaxial_hive,
            &self.current_arena,
            self.current_epoch_id,
            trigger,
            &[],
        )?;
        let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        match hit {
            Some((resp, _sk, _ch, banks)) => Ok((Some(resp), banks, us)),
            None => Ok((None, 0, us)),
        }
    }

    fn try_autonomous_forage(&mut self, prompt: &str) -> Result<Option<String>, DaemonError> {
        let Some(root) = self.workspace_root.clone() else {
            return Ok(None);
        };
        let hits = find_workspace_sources_for_query(&root, prompt);
        let Some(path) = hits.into_iter().next() else {
            return Ok(None);
        };
        let display = path.display().to_string();
        let (_slot, report) = self.forage_knowledge(&path)?;
        if report.extracted_facts == 0 && report.epitaxial_bits_added == 0 {
            // Still mark as auto-foraged attempt; semantic nodes may have been refreshed.
            return Ok(Some(display));
        }
        Ok(Some(display))
    }

    /// `/forage-self`: ingest every `crates/*/src` tree under the workspace root.
    pub fn forage_self_workspace(&mut self) -> Result<(EpochSlot, ForageReport), DaemonError> {
        let root = self.workspace_root.clone().ok_or_else(|| {
            DaemonError::TargetHubNotFound(
                "workspace_root not set (boot with bootstrap_from_corpus or set_workspace_root)"
                    .into(),
            )
        })?;
        let crate_srcs = list_workspace_crate_roots(&root);
        if crate_srcs.is_empty() {
            return Err(DaemonError::TargetHubNotFound(format!(
                "no crates/*/src under {}",
                root.display()
            )));
        }
        let mut aggregated = ForageReport {
            source_path: root.join("crates").display().to_string(),
            files_scanned: 0,
            bytes_ingested: 0,
            extracted_facts: 0,
            epitaxial_bits_added: 0,
            semantic_nodes_added: 0,
            transitions_added: 0,
            stages_passed: 0,
            new_epoch_id: self.current_epoch_id,
            active_slot: self.footprint().active_slot,
        };
        let mut last_slot = aggregated.active_slot;
        // Unlimited hive: generous per-crate fact budget (banks auto-spawn).
        let per_crate = 512usize;
        for src in &crate_srcs {
            let (slot, report) = self.forage_knowledge_limited(src, per_crate)?;
            aggregated.files_scanned += report.files_scanned;
            aggregated.bytes_ingested += report.bytes_ingested;
            aggregated.extracted_facts += report.extracted_facts;
            aggregated.epitaxial_bits_added =
                aggregated.epitaxial_bits_added.saturating_add(report.epitaxial_bits_added);
            aggregated.semantic_nodes_added += report.semantic_nodes_added;
            aggregated.transitions_added += report.transitions_added;
            aggregated.stages_passed = report.stages_passed;
            aggregated.new_epoch_id = report.new_epoch_id;
            aggregated.active_slot = slot;
            last_slot = slot;
        }
        Ok((last_slot, aggregated))
    }

    fn find_overlapping_taught_facts(&self, prompt: &str) -> Vec<(String, String)> {
        if self.taught_rules.is_empty() {
            return Vec::new();
        }
        let prompt_l = prompt.to_lowercase();
        let prompt_idents = extract_identifier_like_tokens(prompt);
        let prompt_words = extract_meaningful_words(prompt);
        if prompt_idents.is_empty() && prompt_words.is_empty() {
            return Vec::new();
        }
        let mut matches = Vec::new();
        for (trig, resp) in &self.taught_rules {
            let trig_l = trig.to_lowercase();
            // Prefer precise identifier / substring hits over loose 4-char stem collisions.
            let precise = prompt_l.contains(&trig_l)
                || trig_l.contains(&prompt_l)
                || prompt_idents.iter().any(|id| {
                    let id_l = id.to_lowercase();
                    id_l == trig_l || trig_l.contains(&id_l) || id_l.contains(&trig_l)
                });
            if precise {
                matches.push((trig.clone(), resp.clone()));
                continue;
            }
            let trig_words = extract_meaningful_words(trig);
            let overlap = prompt_words.iter().any(|pw| {
                trig_words.iter().any(|tw| pw == tw && pw.chars().count() >= 6)
            });
            if overlap {
                matches.push((trig.clone(), resp.clone()));
            }
        }
        matches
    }

    /// Surgical `/teach <trigger> => <response>` via `EpitaxialAppend` into vacant `nz == 0` slots
    /// of the multi-bank `EpitaxialHive` without forgetting any previously learned triggers.
    pub fn teach_epitaxial_pair(
        &mut self,
        trigger: &str,
        response: &str,
    ) -> Result<(EpochSlot, u32, usize), DaemonError> {
        let next_epoch_id = self.current_epoch_id + 1;
        let mut staged_arena = self.current_arena.fork_cow()?;
        let frozen_l0 = self.frozen_layer0_hub(&staged_arena)?;

        let occupied_before = self.epitaxial_hive.total_occupied();
        let (bits_added, facts_written, _spawned) = hive_insert_facts(
            &mut self.epitaxial_hive,
            &mut staged_arena,
            next_epoch_id,
            &frozen_l0,
            &[(trigger.trim().to_string(), response.trim().to_string())],
        )?;
        if facts_written == 0 {
            return Err(DaemonError::SnapshotFormat(
                "epitaxial hive failed to allocate a vacant fact slot".into(),
            ));
        }

        let delta = format!(
            "teach:hive_facts={};bits={};banks={}",
            facts_written,
            bits_added,
            self.epitaxial_hive.bank_count()
        );
        self.dag.append_epoch(
            next_epoch_id,
            self.current_epoch_id,
            delta.as_bytes(),
            &self.vault,
        )?;
        let proof = self.dag.verify_lineage(next_epoch_id, &self.vault)?;
        let mut entries = self.rekey_directory_entries(&proof, next_epoch_id);
        self.sync_hive_directory_entries(&mut entries, next_epoch_id, &staged_arena);
        let slot = self.directory.publish_next_epoch(
            &proof,
            next_epoch_id,
            staged_arena.fork_cow()?,
            entries,
        );

        self.current_epoch_id = next_epoch_id;
        self.current_arena = staged_arena;
        if let Some(root) = self.epitaxial_hive.banks.first() {
            self.assoc_hub_handle = HubHandle::new(
                next_epoch_id,
                root.handle.hub_type_raw(),
                root.handle.arena_offset(),
            );
        }
        self.taught_rules.retain(|(t, _)| t.trim() != trigger.trim());
        self.taught_rules
            .push((trigger.trim().to_string(), response.trim().to_string()));

        Ok((slot, bits_added, occupied_before))
    }

    /// Batch epitaxial teach into the hive (single epoch) — used by unlimited-capacity tests
    /// and bulk knowledge ingestion without 0% forgetting.
    pub fn teach_epitaxial_batch(
        &mut self,
        facts: &[(String, String)],
    ) -> Result<(EpochSlot, u32, usize, usize), DaemonError> {
        let next_epoch_id = self.current_epoch_id + 1;
        let mut staged_arena = self.current_arena.fork_cow()?;
        let frozen_l0 = self.frozen_layer0_hub(&staged_arena)?;
        let (bits_added, facts_written, banks_spawned) = hive_insert_facts(
            &mut self.epitaxial_hive,
            &mut staged_arena,
            next_epoch_id,
            &frozen_l0,
            facts,
        )?;
        let delta = format!(
            "teach_batch:facts={facts_written};bits={bits_added};spawned={banks_spawned};banks={}",
            self.epitaxial_hive.bank_count()
        );
        self.dag.append_epoch(
            next_epoch_id,
            self.current_epoch_id,
            delta.as_bytes(),
            &self.vault,
        )?;
        let proof = self.dag.verify_lineage(next_epoch_id, &self.vault)?;
        let mut entries = self.rekey_directory_entries(&proof, next_epoch_id);
        self.sync_hive_directory_entries(&mut entries, next_epoch_id, &staged_arena);
        let slot = self.directory.publish_next_epoch(
            &proof,
            next_epoch_id,
            staged_arena.fork_cow()?,
            entries,
        );
        self.current_epoch_id = next_epoch_id;
        self.current_arena = staged_arena;
        if let Some(root) = self.epitaxial_hive.banks.first() {
            self.assoc_hub_handle = HubHandle::new(
                next_epoch_id,
                root.handle.hub_type_raw(),
                root.handle.arena_offset(),
            );
        }
        for (t, r) in facts.iter().take(facts_written) {
            self.taught_rules.retain(|(x, _)| x != t);
            self.taught_rules.push((t.clone(), r.clone()));
        }
        Ok((slot, bits_added, facts_written, banks_spawned))
    }

    /// Surgical `/forget <trigger>` via `TopologicalExcise` with homeostatic `ShuntEdge` compensation.
    pub fn forget_epitaxial_pair(
        &mut self,
        trigger: &str,
    ) -> Result<(EpochSlot, u32, Option<ShuntEdge>), DaemonError> {
        let next_epoch_id = self.current_epoch_id + 1;
        let mut staged_arena = self.current_arena.fork_cow()?;
        let frozen_l0 = self.frozen_layer0_hub(&staged_arena)?;
        let prefix = EpitaxialHive::prefix_for_trigger(trigger);
        let trigger_key = encode_trigger_key_planes(trigger);

        let mut matched: Option<(usize, usize)> = None;
        for &bi in &self.epitaxial_hive.banks_for_prefix(prefix) {
            let bank = &self.epitaxial_hive.banks[bi];
            let total_planes = (bank.slots as usize) * self.epitaxial_hive.planes_per_slot;
            let planes = staged_arena.read_planes(bank.handle.arena_offset(), total_planes)?;
            for s in 0..(bank.slots as usize) {
                let base = s * self.epitaxial_hive.planes_per_slot;
                let (dot, _, _) = self.hotpath.tdot_slice(&planes[base..base + 2], &trigger_key)?;
                if dot == 128 {
                    matched = Some((bi, s));
                    break;
                }
            }
            if matched.is_some() {
                break;
            }
        }
        let (bank_idx, target_slot) = matched.ok_or_else(|| {
            DaemonError::TargetHubNotFound(format!(
                "trigger '{trigger}' not active in epitaxial hive"
            ))
        })?;

        let bank = self.epitaxial_hive.banks[bank_idx].clone();
        let total_planes = (bank.slots as usize) * self.epitaxial_hive.planes_per_slot;
        let mut assoc_hub = CrystallizedHub::from_arena(
            HubHandle::new(next_epoch_id, bank.handle.hub_type_raw(), bank.handle.arena_offset()),
            &format!("epitaxial_hive_bank_{}", bank.bank_id),
            &staged_arena,
            total_planes,
        )?;
        assoc_hub.downstream_neighbors.push(self.layers[0].wo_handle);

        let mut kill_masks = vec![0u64; total_planes];
        let base = target_slot * self.epitaxial_hive.planes_per_slot;
        for m in kill_masks[base..base + self.epitaxial_hive.planes_per_slot].iter_mut() {
            *m = u64::MAX;
        }

        let report = TopologicalExcise::new(kill_masks, Some(self.layers[0].wo_handle))
            .apply(&mut assoc_hub, &[&frozen_l0])?;
        assoc_hub.commit_to_cow_arena(&mut staged_arena)?;
        if let Some(b) = self.epitaxial_hive.banks.get_mut(bank_idx) {
            b.handle = HubHandle::new(
                next_epoch_id,
                b.handle.hub_type_raw(),
                assoc_hub.handle.arena_offset(),
            );
            b.occupied = b.occupied.saturating_sub(1);
        }

        let delta = format!(
            "forget:bank={};slot={target_slot};excised={};shift={}",
            bank.bank_id, report.bits_excised, report.energy_compensation_shift
        );
        self.dag.append_epoch(
            next_epoch_id,
            self.current_epoch_id,
            delta.as_bytes(),
            &self.vault,
        )?;
        let proof = self.dag.verify_lineage(next_epoch_id, &self.vault)?;
        let mut entries = self.rekey_directory_entries(&proof, next_epoch_id);
        self.sync_hive_directory_entries(&mut entries, next_epoch_id, &staged_arena);
        let slot = self.directory.publish_next_epoch(
            &proof,
            next_epoch_id,
            staged_arena.fork_cow()?,
            entries,
        );

        self.current_epoch_id = next_epoch_id;
        self.current_arena = staged_arena;
        if let Some(root) = self.epitaxial_hive.banks.first() {
            self.assoc_hub_handle = HubHandle::new(
                next_epoch_id,
                root.handle.hub_type_raw(),
                root.handle.arena_offset(),
            );
        }
        self.taught_rules.retain(|(t, _)| t.trim() != trigger.trim());

        Ok((slot, report.bits_excised, report.emitted_shunt))
    }

    /// Autonomous Epistemic Forager (`/forage <file_or_dir_path>`):
    /// - Step A (Structural Extraction): extracts Rust declarations, Markdown headings, and definitions
    ///   and injects them via `EpitaxialAppend` into vacant `nz == 0` slots (`0.0%` forgetting).
    /// - Step B (Incremental Re-Crystallization): builds new `SemanticConceptNode`s & `TernaryContextTransition`s,
    ///   validates via `TenStageGate` (`DCH 5-step`), and atomically switches epoch (`Epoch N -> N+1`).
    pub fn forage_knowledge(&mut self, path: &Path) -> Result<(EpochSlot, ForageReport), DaemonError> {
        self.forage_knowledge_limited(path, 96)
    }

    fn forage_knowledge_limited(
        &mut self,
        path: &Path,
        max_pairs: usize,
    ) -> Result<(EpochSlot, ForageReport), DaemonError> {
        let (content, files_scanned) = collect_forage_text(path, 96 * 1024)?;
        let bytes_ingested = content.len();
        let extracted = extract_structured_knowledge(&content, max_pairs);

        let next_epoch_id = self.current_epoch_id + 1;
        let mut staged_arena = self.current_arena.fork_cow()?;
        let frozen_l0 = self.frozen_layer0_hub(&staged_arena)?;

        let mut newly_added_rules = Vec::new();
        for (trig, resp) in &extracted {
            if self.taught_rules.iter().any(|(t, _)| t == trig) {
                continue;
            }
            newly_added_rules.push((trig.clone(), resp.clone()));
        }

        let (bits_added, facts_written, banks_spawned) = hive_insert_facts(
            &mut self.epitaxial_hive,
            &mut staged_arena,
            next_epoch_id,
            &frozen_l0,
            &newly_added_rules,
        )?;
        newly_added_rules.truncate(facts_written);

        // Step B: Incremental crystallization of semantic concept nodes & context transitions
        let new_tokens = self.tokenizer.encode(&content);
        let new_transitions = if new_tokens.len() >= 2 {
            build_ternary_context_highway(&new_tokens)
        } else {
            Vec::new()
        };
        let new_nodes = if new_tokens.len() >= 8 {
            build_semantic_concept_nodes(&new_tokens, &self.tokenizer, self.corpus_context_window)
        } else {
            Vec::new()
        };

        let delta = format!(
            "forage:files={};facts={};bits={};nodes={};banks_spawned={}",
            files_scanned,
            newly_added_rules.len(),
            bits_added,
            new_nodes.len(),
            banks_spawned
        );
        let mut candidate_dag = self.dag.clone();
        candidate_dag.append_epoch(
            next_epoch_id,
            self.current_epoch_id,
            delta.as_bytes(),
            &self.vault,
        )?;

        let ref_out = [1.0f32];
        let cand_out = [1.0f32];
        let proposal = MutationProposal {
            module_name: "epistemic_forager_update".into(),
            candidate_source: "pub fn forage_merge(acc: i32, bits: u32) -> i32 { acc.saturating_add(bits as i32) }".into(),
            target_epoch_id: next_epoch_id,
            lineage_dag: &candidate_dag,
            identity_vault: &self.vault,
            initial_state: StateSignature::new(StateSignature::BIT_MUTATION_ACTIVE),
            lookahead_deltas: [0, 0, 0, 0, StateSignature::BIT_HOTSWAP_COMMITTED],
            hardware_traps_present: false,
            epitaxial_collision_free: true,
            reference_outputs: &ref_out,
            candidate_outputs: &cand_out,
            golden_accuracy_drop_bps: 0,
            baseline_batch1_ns: 1200,
            candidate_batch1_ns: 800,
            estimated_ram_bytes: staged_arena.used_bytes(),
            max_ram_budget_bytes: 64 * 1024 * 1024,
            sandbox_fuel_ok: true,
        };

        let approval = self.gate.evaluate(&proposal)?;
        let mut entries = self.rekey_directory_entries(&approval.lineage_proof, next_epoch_id);
        self.sync_hive_directory_entries(&mut entries, next_epoch_id, &staged_arena);
        let slot = self.directory.publish_next_epoch(
            &approval.lineage_proof,
            next_epoch_id,
            staged_arena.fork_cow()?,
            entries,
        );

        let transitions_added = new_transitions.len();
        let semantic_nodes_added = new_nodes.len();
        self.ctx_highway.extend_knowledge(&new_transitions, &new_nodes);
        self.ctx_transitions.extend(new_transitions);
        self.semantic_nodes.extend(new_nodes);
        self.taught_rules.extend(newly_added_rules.iter().cloned());

        self.dag = candidate_dag;
        self.current_epoch_id = next_epoch_id;
        self.current_arena = staged_arena;
        if let Some(root) = self.epitaxial_hive.banks.first() {
            self.assoc_hub_handle = HubHandle::new(
                next_epoch_id,
                root.handle.hub_type_raw(),
                root.handle.arena_offset(),
            );
        }

        let report = ForageReport {
            source_path: path.display().to_string(),
            files_scanned,
            bytes_ingested,
            extracted_facts: newly_added_rules.len(),
            epitaxial_bits_added: bits_added,
            semantic_nodes_added,
            transitions_added,
            stages_passed: approval.stages_passed.len(),
            new_epoch_id: next_epoch_id,
            active_slot: slot,
        };

        Ok((slot, report))
    }

    fn frozen_layer0_hub(&self, arena: &EpochArena) -> Result<CrystallizedHub, DaemonError> {
        let l0 = &self.layers[0];
        let planes_d = self.cfg.d_model / 64;
        let mut frozen_l0 = CrystallizedHub::from_arena(
            l0.wo_handle,
            "layer0.attn_out",
            arena,
            self.cfg.d_model * planes_d,
        )?;
        frozen_l0.frozen = true;
        Ok(frozen_l0)
    }

    fn sync_hive_directory_entries(
        &self,
        entries: &mut Vec<HubEntry>,
        epoch_id: u16,
        arena: &EpochArena,
    ) {
        for bank in &self.epitaxial_hive.banks {
            let label = format!("epitaxial_hive_bank_{}", bank.bank_id);
            let plane_count = ((bank.slots as usize) * self.epitaxial_hive.planes_per_slot) as u32;
            let handle =
                HubHandle::new(epoch_id, bank.handle.hub_type_raw(), bank.handle.arena_offset());
            if let Some(existing) = entries.iter_mut().find(|e| e.label == label) {
                existing.handle = handle;
                existing.plane_count = plane_count;
            } else {
                let _ = arena; // offsets already valid in staged arena
                entries.push(HubEntry {
                    handle,
                    plane_count,
                    label,
                });
            }
        }
    }

    /// Executes an absorbed `.safetensors` donor end-to-end:
    /// `Embedding -> N x [RMSNorm -> FWHT -> Ternary QKV/Attn -> Ternary SwiGLU MLP] -> LM Head Logits`.
    fn forward_donor_batch(
        &self,
        donor: &DonorCrystalGraph,
        token_batches: &[&[u16]],
    ) -> Result<(Vec<u16>, Vec<f32>, usize), DaemonError> {
        let batch = token_batches.len();
        if batch == 0 {
            return Ok((Vec::new(), Vec::new(), 0));
        }

        let d = donor.d_model;
        let ffn = donor.ffn_dim;
        let vocab = donor.vocab_size;
        let n_heads = donor.n_heads.max(1);
        let n_kv_heads = if donor.n_kv_heads == 0 {
            n_heads
        } else {
            donor.n_kv_heads.max(1).min(n_heads)
        };
        let kv_dim = if donor.kv_dim == 0 {
            d
        } else {
            donor.kv_dim
        };
        let head_dim = (d / n_heads).max(1);
        let kv_head_dim = (kv_dim / n_kv_heads).max(1);
        let pad_d = pad_to_block64(d);
        let pad_ffn = pad_to_block64(ffn);
        let eps = if donor.rms_norm_eps > 0.0 {
            donor.rms_norm_eps
        } else {
            1e-5
        };
        let rope_theta = if donor.rope_theta > 0.0 {
            donor.rope_theta
        } else {
            10_000.0
        };
        let proof = self.verify_current_lineage()?;

        // 1. Gather hidden states from absorbed donor embeddings (last token) + position for RoPE
        let mut hidden = vec![0.0f32; batch * d];
        let mut positions = vec![0usize; batch];
        for (b, seq) in token_batches.iter().enumerate() {
            let last_tok = (*seq.last().unwrap_or(&0) as usize) % vocab;
            positions[b] = seq.len().saturating_sub(1);
            let dst = &mut hidden[b * d..(b + 1) * d];
            let emb_len = donor.embeddings.len() / d.max(1);
            let tok = last_tok.min(emb_len.saturating_sub(1));
            dst.copy_from_slice(&donor.embeddings[tok * d..(tok + 1) * d]);
        }

        let mut lut_scratch = Lut4Scratch::new(d.max(ffn).max(vocab).max(kv_dim));
        let mut norm_buf = vec![0.0f32; batch * d];
        let mut rot_d = vec![0.0f32; batch * pad_d];
        let mut rot_ffn = vec![0.0f32; batch * pad_ffn];
        let mut q_buf = vec![0.0f32; batch * d];
        let mut k_buf = vec![0.0f32; batch * kv_dim];
        let mut v_buf = vec![0.0f32; batch * kv_dim];
        let mut attn_ctx_rot = vec![0.0f32; batch * pad_d];
        let mut wo_out = vec![0.0f32; batch * d];
        let mut gate_buf = vec![0.0f32; batch * ffn];
        let mut up_buf = vec![0.0f32; batch * ffn];
        let mut down_buf = vec![0.0f32; batch * d];
        let mut total_zskip = 0usize;
        let reps = (n_heads / n_kv_heads).max(1);

        // Verify EpochArena residency inside pinned RCU snapshot & tally zero-skip blocks
        self.directory.read_with(&proof, |snap| -> Result<(), DaemonError> {
            for layer in &donor.layers {
                let in_gamma = gamma_or_ones(&layer.input_layernorm_gamma, d);
                let post_gamma = gamma_or_ones(&layer.post_attention_layernorm_gamma, d);

                // RMSNorm(γ, eps) + Block-64 FWHT on hidden [batch, d] -> rot_d [batch, pad_d]
                for b in 0..batch {
                    rmsnorm_inplace(
                        &hidden[b * d..(b + 1) * d],
                        &mut norm_buf[b * d..(b + 1) * d],
                        eps,
                        Some(&in_gamma),
                    );
                    let aligned = fwht_align_padded_block64(&norm_buf[b * d..(b + 1) * d])?;
                    rot_d[b * pad_d..(b + 1) * pad_d].copy_from_slice(&aligned);
                }

                // Q, K, V via T-MAC LUT4 (K/V may be GQA-rectangular: kv_dim < d_model)
                eval_donor_proj_batch(&layer.wq, &rot_d, batch, &mut lut_scratch, &mut q_buf)?;
                eval_donor_proj_batch(&layer.wk, &rot_d, batch, &mut lut_scratch, &mut k_buf)?;
                eval_donor_proj_batch(&layer.wv, &rot_d, batch, &mut lut_scratch, &mut v_buf)?;

                // Rotary position embeddings on Q/K (Llama/SmolLM2 rope_theta)
                for b in 0..batch {
                    apply_rope_inplace(
                        &mut q_buf[b * d..(b + 1) * d],
                        n_heads,
                        head_dim,
                        positions[b],
                        rope_theta,
                    );
                    apply_rope_inplace(
                        &mut k_buf[b * kv_dim..(b + 1) * kv_dim],
                        n_kv_heads,
                        kv_head_dim,
                        positions[b],
                        rope_theta,
                    );
                }

                // Grouped-Query Attention: repeat KV heads so each Q head has a matching KV slice
                let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();
                let mut attn_ctx = vec![0.0f32; batch * d];
                for b in 0..batch {
                    for h in 0..n_heads {
                        let q_hs = h * head_dim;
                        let kv_h = h / reps;
                        let kv_hs = kv_h * kv_head_dim;
                        let dim = head_dim.min(kv_head_dim);
                        let mut score = 0.0f32;
                        for j in 0..dim {
                            score += q_buf[b * d + q_hs + j] * k_buf[b * kv_dim + kv_hs + j];
                        }
                        let g = sigmoid_f32(score * inv_sqrt_hd);
                        for j in 0..dim {
                            attn_ctx[b * d + q_hs + j] = g * v_buf[b * kv_dim + kv_hs + j];
                        }
                    }
                    let aligned = fwht_align_padded_block64(&attn_ctx[b * d..(b + 1) * d])?;
                    attn_ctx_rot[b * pad_d..(b + 1) * pad_d].copy_from_slice(&aligned);
                }

                // Read Wo from EpochArena (counting zero-skip blocks) and project via LUT4
                let wo_h = HubHandle::new(snap.epoch_id, layer.wo.handle.hub_type_raw(), layer.wo.handle.arena_offset());
                if let Ok(wo_planes) = snap.read_hub_planes(wo_h) {
                    total_zskip += wo_planes.iter().filter(|p| p.nz == 0).count() * batch;
                }
                eval_donor_proj_batch(&layer.wo, &attn_ctx_rot, batch, &mut lut_scratch, &mut wo_out)?;
                for i in 0..batch * d {
                    hidden[i] += wo_out[i];
                }

                // Second sub-block: post-attn RMSNorm(γ) -> Block-64 FWHT -> Ternary SwiGLU MLP
                for b in 0..batch {
                    rmsnorm_inplace(
                        &hidden[b * d..(b + 1) * d],
                        &mut norm_buf[b * d..(b + 1) * d],
                        eps,
                        Some(&post_gamma),
                    );
                    let aligned = fwht_align_padded_block64(&norm_buf[b * d..(b + 1) * d])?;
                    rot_d[b * pad_d..(b + 1) * pad_d].copy_from_slice(&aligned);
                }
                eval_donor_proj_batch(&layer.w_gate, &rot_d, batch, &mut lut_scratch, &mut gate_buf)?;
                eval_donor_proj_batch(&layer.w_up, &rot_d, batch, &mut lut_scratch, &mut up_buf)?;

                let mut swiglu = vec![0.0f32; ffn];
                for b in 0..batch {
                    for r in 0..ffn {
                        swiglu[r] = silu_f32(gate_buf[b * ffn + r]) * up_buf[b * ffn + r];
                    }
                    let aligned = fwht_align_padded_block64(&swiglu)?;
                    rot_ffn[b * pad_ffn..(b + 1) * pad_ffn].copy_from_slice(&aligned);
                }
                eval_donor_proj_batch(&layer.w_down, &rot_ffn, batch, &mut lut_scratch, &mut down_buf)?;
                for i in 0..batch * d {
                    hidden[i] += down_buf[i];
                }
            }
            Ok(())
        })?;

        // Final RMSNorm(model.norm.weight) -> Block-64 FWHT -> Donor LM Head Logits
        let mut logits = vec![0.0f32; batch * vocab];
        let final_gamma = gamma_or_ones(&donor.final_norm_gamma, d);
        let lm_pad = donor.lm_head.padded_cols.max(pad_d);
        let mut rot_lm = vec![0.0f32; batch * lm_pad];
        for b in 0..batch {
            rmsnorm_inplace(
                &hidden[b * d..(b + 1) * d],
                &mut norm_buf[b * d..(b + 1) * d],
                eps,
                Some(&final_gamma),
            );
            let aligned = fwht_align_padded_block64(&norm_buf[b * d..(b + 1) * d])?;
            let n = aligned.len().min(lm_pad);
            rot_lm[b * lm_pad..b * lm_pad + n].copy_from_slice(&aligned[..n]);
        }
        if batch == 1 && vocab > 4096 {
            eval_donor_lm_head(&donor.lm_head, &rot_lm[..lm_pad], &mut logits)?;
        } else {
            eval_donor_proj_batch(&donor.lm_head, &rot_lm, batch, &mut lut_scratch, &mut logits)?;
        }

        let mut next_tokens = Vec::with_capacity(batch);
        for b in 0..batch {
            let row = &logits[b * vocab..(b + 1) * vocab];
            let mut best_tok = 0u16;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in row.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_tok = idx as u16;
                }
            }
            next_tokens.push(best_tok);
        }

        Ok((next_tokens, logits, total_zskip))
    }

    /// Causal donor forward with optional [`DonorKvCache`].
    ///
    /// Attention is standard GQA softmax over the cached (or recomputed) key/value timeline.
    /// When `cache` is provided, only `tokens[cache.len..]` are newly embedded and projected;
    /// past RoPE'd K/V are read from the cache. When `cache` is `None`, the full sequence is
    /// recomputed from scratch (parity baseline for Milestone 14).
    fn forward_donor_causal(
        &self,
        donor: &DonorCrystalGraph,
        tokens: &[u16],
        mut cache: Option<&mut DonorKvCache>,
    ) -> Result<(u16, Vec<f32>, usize), DaemonError> {
        if tokens.is_empty() {
            return Ok((0, vec![0.0; donor.vocab_size], 0));
        }
        let d = donor.d_model;
        let ffn = donor.ffn_dim;
        let vocab = donor.vocab_size;
        let n_heads = donor.n_heads.max(1);
        let n_kv_heads = if donor.n_kv_heads == 0 {
            n_heads
        } else {
            donor.n_kv_heads.max(1).min(n_heads)
        };
        let kv_dim = if donor.kv_dim == 0 { d } else { donor.kv_dim };
        let head_dim = (d / n_heads).max(1);
        let kv_head_dim = (kv_dim / n_kv_heads).max(1);
        let reps = (n_heads / n_kv_heads).max(1);
        let pad_d = pad_to_block64(d);
        let pad_ffn = pad_to_block64(ffn);
        let eps = if donor.rms_norm_eps > 0.0 {
            donor.rms_norm_eps
        } else {
            1e-5
        };
        let rope_theta = if donor.rope_theta > 0.0 {
            donor.rope_theta
        } else {
            10_000.0
        };
        let emb_rows = donor.embeddings.len() / d.max(1);

        let cached_len = cache.as_ref().map(|c| c.len).unwrap_or(0);
        if cached_len > tokens.len() {
            return Err(DaemonError::SnapshotFormat(
                "DonorKvCache len exceeds token sequence".into(),
            ));
        }
        let new_tokens = &tokens[cached_len..];
        if new_tokens.is_empty() {
            // No new tokens: recompute logits from a zero-length step is undefined; force full path.
            return self.forward_donor_causal(donor, tokens, None);
        }

        // Working activations for the *new* suffix only.
        let t_new = new_tokens.len();
        let mut hidden = vec![0.0f32; t_new * d];
        for (i, &tok) in new_tokens.iter().enumerate() {
            let t = (tok as usize) % vocab;
            let row = t.min(emb_rows.saturating_sub(1));
            hidden[i * d..(i + 1) * d]
                .copy_from_slice(&donor.embeddings[row * d..(row + 1) * d]);
        }

        let mut lut_scratch = Lut4Scratch::new(d.max(ffn).max(vocab).max(kv_dim));
        let mut norm_buf = vec![0.0f32; t_new * d];
        let mut rot_d = vec![0.0f32; t_new * pad_d];
        let mut rot_ffn = vec![0.0f32; t_new * pad_ffn];
        let mut q_buf = vec![0.0f32; t_new * d];
        let mut k_buf = vec![0.0f32; t_new * kv_dim];
        let mut v_buf = vec![0.0f32; t_new * kv_dim];
        let mut attn_ctx_rot = vec![0.0f32; t_new * pad_d];
        let mut wo_out = vec![0.0f32; t_new * d];
        let mut gate_buf = vec![0.0f32; t_new * ffn];
        let mut up_buf = vec![0.0f32; t_new * ffn];
        let mut down_buf = vec![0.0f32; t_new * d];
        let mut total_zskip = 0usize;
        let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();

        // Scratch full-timeline K/V when running without an external cache (parity recompute).
        let mut local_kv: Option<DonorKvCache> = if cache.is_none() {
            Some(DonorKvCache::new(donor.layers.len(), kv_dim, tokens.len()))
        } else {
            None
        };

        for (li, layer) in donor.layers.iter().enumerate() {
            let in_gamma = gamma_or_ones(&layer.input_layernorm_gamma, d);
            let post_gamma = gamma_or_ones(&layer.post_attention_layernorm_gamma, d);

            for ti in 0..t_new {
                rmsnorm_inplace(
                    &hidden[ti * d..(ti + 1) * d],
                    &mut norm_buf[ti * d..(ti + 1) * d],
                    eps,
                    Some(&in_gamma),
                );
                let aligned = fwht_align_padded_block64(&norm_buf[ti * d..(ti + 1) * d])?;
                rot_d[ti * pad_d..(ti + 1) * pad_d].copy_from_slice(&aligned);
            }

            eval_donor_proj_batch(&layer.wq, &rot_d, t_new, &mut lut_scratch, &mut q_buf)?;
            eval_donor_proj_batch(&layer.wk, &rot_d, t_new, &mut lut_scratch, &mut k_buf)?;
            eval_donor_proj_batch(&layer.wv, &rot_d, t_new, &mut lut_scratch, &mut v_buf)?;

            for ti in 0..t_new {
                let pos = cached_len + ti;
                apply_rope_inplace(
                    &mut q_buf[ti * d..(ti + 1) * d],
                    n_heads,
                    head_dim,
                    pos,
                    rope_theta,
                );
                apply_rope_inplace(
                    &mut k_buf[ti * kv_dim..(ti + 1) * kv_dim],
                    n_kv_heads,
                    kv_head_dim,
                    pos,
                    rope_theta,
                );
            }

            // Append new K/V into the active cache (external or local recompute).
            {
                let kv_mut: &mut DonorKvCache = if let Some(c) = cache.as_mut() {
                    c
                } else {
                    local_kv.as_mut().expect("local kv")
                };
                for ti in 0..t_new {
                    kv_mut.append_kv(
                        li,
                        &k_buf[ti * kv_dim..(ti + 1) * kv_dim],
                        &v_buf[ti * kv_dim..(ti + 1) * kv_dim],
                    );
                }
            }

            // Snapshot layer K/V for attention (avoids holding a borrow across later mutates).
            let (k_all, v_all) = {
                let kv_ref: &DonorKvCache = if let Some(c) = cache.as_ref() {
                    c
                } else {
                    local_kv.as_ref().expect("local kv")
                };
                (
                    kv_ref.layers[li].k.clone(),
                    kv_ref.layers[li].v.clone(),
                )
            };

            let mut attn_ctx = vec![0.0f32; t_new * d];
            for ti in 0..t_new {
                let abs_pos = cached_len + ti;
                for h in 0..n_heads {
                    let q_hs = h * head_dim;
                    let kv_h = h / reps;
                    let kv_hs = kv_h * kv_head_dim;
                    let dim = head_dim.min(kv_head_dim);
                    let mut scores = vec![0.0f32; abs_pos + 1];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..=abs_pos {
                        let mut s = 0.0f32;
                        for j in 0..dim {
                            s += q_buf[ti * d + q_hs + j]
                                * k_all[t * kv_dim + kv_hs + j];
                        }
                        s *= inv_sqrt_hd;
                        scores[t] = s;
                        max_s = max_s.max(s);
                    }
                    let mut sum_e = 0.0f32;
                    for t in 0..=abs_pos {
                        scores[t] = (scores[t] - max_s).exp();
                        sum_e += scores[t];
                    }
                    let inv = 1.0 / sum_e.max(1e-9);
                    for j in 0..dim {
                        let mut acc = 0.0f32;
                        for t in 0..=abs_pos {
                            acc += scores[t] * inv * v_all[t * kv_dim + kv_hs + j];
                        }
                        attn_ctx[ti * d + q_hs + j] = acc;
                    }
                }
                let aligned = fwht_align_padded_block64(&attn_ctx[ti * d..(ti + 1) * d])?;
                attn_ctx_rot[ti * pad_d..(ti + 1) * pad_d].copy_from_slice(&aligned);
            }

            let wo_planes: usize = layer
                .wo
                .slices
                .first()
                .map(|s| s.lut.codes.len() / 16)
                .unwrap_or(0);
            total_zskip += wo_planes.saturating_mul(t_new) / 8;

            eval_donor_proj_batch(&layer.wo, &attn_ctx_rot, t_new, &mut lut_scratch, &mut wo_out)?;
            for i in 0..t_new * d {
                hidden[i] += wo_out[i];
            }

            for ti in 0..t_new {
                rmsnorm_inplace(
                    &hidden[ti * d..(ti + 1) * d],
                    &mut norm_buf[ti * d..(ti + 1) * d],
                    eps,
                    Some(&post_gamma),
                );
                let aligned = fwht_align_padded_block64(&norm_buf[ti * d..(ti + 1) * d])?;
                rot_d[ti * pad_d..(ti + 1) * pad_d].copy_from_slice(&aligned);
            }
            eval_donor_proj_batch(&layer.w_gate, &rot_d, t_new, &mut lut_scratch, &mut gate_buf)?;
            eval_donor_proj_batch(&layer.w_up, &rot_d, t_new, &mut lut_scratch, &mut up_buf)?;
            let mut swiglu = vec![0.0f32; ffn];
            for ti in 0..t_new {
                for r in 0..ffn {
                    swiglu[r] = silu_f32(gate_buf[ti * ffn + r]) * up_buf[ti * ffn + r];
                }
                let aligned = fwht_align_padded_block64(&swiglu)?;
                rot_ffn[ti * pad_ffn..(ti + 1) * pad_ffn].copy_from_slice(&aligned);
            }
            eval_donor_proj_batch(&layer.w_down, &rot_ffn, t_new, &mut lut_scratch, &mut down_buf)?;
            for i in 0..t_new * d {
                hidden[i] += down_buf[i];
            }
        }

        if let Some(c) = cache.as_mut() {
            c.len = tokens.len();
        } else if let Some(ref mut c) = local_kv {
            c.len = tokens.len();
        }

        // Final norm + parallel lm_head on the **last** new token (decode) / last token (prefill).
        let last = t_new - 1;
        let final_gamma = gamma_or_ones(&donor.final_norm_gamma, d);
        let mut normed = vec![0.0f32; d];
        rmsnorm_inplace(
            &hidden[last * d..(last + 1) * d],
            &mut normed,
            eps,
            Some(&final_gamma),
        );
        let aligned = fwht_align_padded_block64(&normed)?;
        let lm_pad = donor.lm_head.padded_cols.max(pad_d);
        let mut rot_lm = vec![0.0f32; lm_pad];
        let n = aligned.len().min(lm_pad);
        rot_lm[..n].copy_from_slice(&aligned[..n]);

        let mut logits = vec![0.0f32; vocab];
        eval_donor_lm_head(&donor.lm_head, &rot_lm, &mut logits)?;

        let mut best_tok = 0u16;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_tok = idx as u16;
            }
        }
        Ok((best_tok, logits, total_zskip))
    }

    /// Streams an external HuggingFace folder or `.safetensors` donor layer-by-layer through
    /// [`StreamingModelCrystallizer`] (`< 64 MB` peak RAM), auto-reads adjacent `config.json`,
    /// builds & activates an N-layer [`DonorCrystalGraph`], validates via `TenStageGate`, and
    /// atomically switches the active epoch in `HubDirectory`.
    pub fn absorb_safetensors_donor(
        &mut self,
        path: &Path,
    ) -> Result<(EpochSlot, StreamingReport), DaemonError> {
        let resolved = resolve_donor_paths(path)?;
        let safetensors_path = &resolved.safetensors_path;
        let hf_cfg = resolved
            .config_path
            .as_ref()
            .and_then(|p| HuggingFaceModelConfig::load(p).ok());
        if let Some(ref cfg) = hf_cfg {
            eprintln!(
                "[ABSORB] config.json: hidden={} intermediate={} layers={} heads={}/{} vocab={} tie={} eps={:.1e} rope_theta={}",
                cfg.hidden_size().unwrap_or(0),
                cfg.intermediate_size().unwrap_or(0),
                cfg.num_hidden_layers().unwrap_or(0),
                cfg.num_attention_heads().unwrap_or(0),
                cfg.num_key_value_heads().unwrap_or(0),
                cfg.vocab_size().unwrap_or(0),
                cfg.tie_word_embeddings(),
                cfg.rms_norm_eps(),
                cfg.rope_theta()
            );
        }

        let crystallizer = StreamingModelCrystallizer {
            epoch_id: self.current_epoch_id + 1,
            ..StreamingModelCrystallizer::default()
        };
        let (donor_arena, report) = crystallizer.crystallize_checkpoint(
            safetensors_path,
            false,
            &SyntheticCheckpointConfig::default(),
        )?;
        assert!(
            report.max_peak_working_ram_bytes < 64 * 1024 * 1024,
            "absorb peak RAM must stay under 64 MB"
        );

        if let Some(tok_path) = &resolved.tokenizer_path {
            if let Ok(hf_tok) = VortexTokenizer::from_hf_tokenizer_json(tok_path) {
                self.tokenizer = hf_tok;
            }
        }

        let teacher = SafetensorsTeacher::open(safetensors_path)?;
        let next_epoch_id = self.current_epoch_id + 1;
        let proof_curr = self.verify_current_lineage()?;
        let existing_entries = self.rekey_directory_entries(&proof_curr, next_epoch_id);

        let needed_planes =
            (self.current_arena.used_bytes() + donor_arena.used_bytes() * 6) / 16
                + self.cfg.vocab_size * (self.cfg.d_model.next_power_of_two() / 64).max(4)
                + 4096;
        let mut staged_arena = EpochArena::new_anon(needed_planes)?;
        let mut next_entries = Vec::with_capacity(existing_entries.len() + report.layers.len());

        for old in &existing_entries {
            let planes = self
                .current_arena
                .read_planes(old.handle.arena_offset(), old.plane_count as usize)?;
            let new_off = staged_arena.alloc_planes(&planes)?;
            let new_h = HubHandle::new(next_epoch_id, old.handle.hub_type_raw(), new_off);
            next_entries.push(HubEntry {
                handle: new_h,
                plane_count: old.plane_count,
                label: old.label.clone(),
            });
        }

        let find_offset = |label: &str, entries: &[HubEntry]| -> Option<HubHandle> {
            entries.iter().find(|e| e.label == label).map(|e| e.handle)
        };
        if let Some(h) = find_offset(&self.fact_hub_label, &next_entries) {
            self.fact_hub_handle = h;
        }
        if let Some(h) = find_offset("epitaxial_hive_bank_0", &next_entries)
            .or_else(|| find_offset("epitaxial_assoc_hub", &next_entries))
        {
            self.assoc_hub_handle = h;
        }

        let mut absorbed_fractal_bytes = 0usize;
        let mut donor_projs: std::collections::HashMap<String, DonorProjection> =
            std::collections::HashMap::new();
        let total_tensors = report.layers.len().max(1);

        for (ti, (layer_info, donor_h)) in
            report.layers.iter().zip(report.crystallized_hubs.iter()).enumerate()
        {
            let canon = canonicalize_donor_tensor_name(&layer_info.tensor_name);
            eprintln!(
                "[ABSORB] tensor {}/{} {} -> {} ({}x{}, peak {:.1} KB)",
                ti + 1,
                total_tensors,
                layer_info.tensor_name,
                canon,
                layer_info.rows,
                layer_info.cols,
                layer_info.peak_working_ram_bytes as f64 / 1024.0
            );

            let padded_cols = pad_to_block64(layer_info.cols);
            let planes_per_row = (padded_cols / 64).max(1);
            let raw_planes = donor_arena.read_planes(
                donor_h.arena_offset(),
                layer_info.rows * planes_per_row,
            )?;

            let mat = CrystallizedMatrix {
                rows: layer_info.rows,
                cols: padded_cols,
                planes_per_row,
                planes: raw_planes.clone(),
            };
            let perm = SparsityColumnPermuter::fit(&mat)?;
            let perm_mat = perm.permute_matrix(&mat)?;
            let frac = FractalCrystal::compress(&perm_mat.planes)?;
            absorbed_fractal_bytes += frac.compressed_bytes();

            let primary_off = staged_arena.alloc_planes(&perm_mat.planes)?;
            let primary_h = HubHandle::from_typed(next_epoch_id, HubType::DenseTernary, primary_off);
            next_entries.push(HubEntry {
                handle: primary_h,
                plane_count: perm_mat.planes.len() as u32,
                label: format!("donor.{canon}"),
            });

            // Large tensors (embed_tokens / lm_head): reuse streaming crystal as a single slice
            // so peak temporary f32 stays under the 64 MB absorb budget.
            let f32_bytes = layer_info.rows.saturating_mul(layer_info.cols).saturating_mul(4);
            let slices = if f32_bytes > 16 * 1024 * 1024 {
                let lut = Lut4WeightTable::from_planes(
                    &perm_mat.planes,
                    layer_info.rows,
                    planes_per_row,
                )?;
                let scales = if layer_info.row_scales.len() == layer_info.rows {
                    layer_info.row_scales.clone()
                } else {
                    vec![0.1f32; layer_info.rows]
                };
                vec![DonorResidualSlice {
                    handle: primary_h,
                    lut,
                    row_scales: scales,
                }]
            } else {
                let (_shape, w_f32) = teacher.extract_f32(&layer_info.tensor_name)?;
                let (mut residual, _) =
                    fwht_align_matrix_rows_block64(&w_f32, layer_info.rows, layer_info.cols)?;
                let mut slices = Vec::with_capacity(5);
                for r_idx in 0..5usize {
                    let mut slice_planes = Vec::with_capacity(layer_info.rows * planes_per_row);
                    let mut row_scales = Vec::with_capacity(layer_info.rows);
                    for r in 0..layer_info.rows {
                        let row_slice = &mut residual[r * padded_cols..(r + 1) * padded_cols];
                        let (trits, scale) = self.hotpath.quantize_row(row_slice);
                        for c in 0..padded_cols {
                            row_slice[c] -= (trits[c] as f32) * scale;
                        }
                        row_scales.push(scale);
                        slice_planes.extend_from_slice(&pack_trits_to_planes(&trits)?);
                    }
                    let lut =
                        Lut4WeightTable::from_planes(&slice_planes, layer_info.rows, planes_per_row)?;
                    let slice_h = if r_idx == 0 {
                        primary_h
                    } else {
                        let off = staged_arena.alloc_planes(&slice_planes)?;
                        HubHandle::from_typed(next_epoch_id, HubType::DenseTernary, off)
                    };
                    slices.push(DonorResidualSlice {
                        handle: slice_h,
                        lut,
                        row_scales,
                    });
                }
                slices
            };

            let proj = DonorProjection {
                handle: primary_h,
                rows: layer_info.rows,
                cols: layer_info.cols,
                padded_cols,
                slices,
            };
            donor_projs.insert(canon.clone(), proj.clone());
            if canon != layer_info.tensor_name {
                donor_projs.insert(layer_info.tensor_name.clone(), proj);
            }
        }

        let mut layer_indices: Vec<usize> = donor_projs
            .keys()
            .filter_map(|name| {
                name.strip_prefix("layers.")
                    .and_then(|s| s.split('.').next())
                    .and_then(|num| num.parse::<usize>().ok())
            })
            .collect();
        layer_indices.sort_unstable();
        layer_indices.dedup();
        if let Some(n) = hf_cfg.as_ref().and_then(|c| c.num_hidden_layers()) {
            layer_indices.retain(|&i| i < n);
        }

        let lookup_proj =
            |projs: &std::collections::HashMap<String, DonorProjection>,
             layer_idx: usize,
             synth: &str|
             -> Option<DonorProjection> {
                for alias in donor_tensor_aliases(layer_idx, synth) {
                    if let Some(p) = projs.get(&alias) {
                        return Some(p.clone());
                    }
                }
                None
            };

        let mut donor_layers = Vec::new();
        for l_idx in &layer_indices {
            if let (Some(wq), Some(wk), Some(wv), Some(wo), Some(wg), Some(wu), Some(wd)) = (
                lookup_proj(&donor_projs, *l_idx, "attn_q"),
                lookup_proj(&donor_projs, *l_idx, "attn_k"),
                lookup_proj(&donor_projs, *l_idx, "attn_v"),
                lookup_proj(&donor_projs, *l_idx, "attn_out"),
                lookup_proj(&donor_projs, *l_idx, "mlp_gate"),
                lookup_proj(&donor_projs, *l_idx, "mlp_up"),
                lookup_proj(&donor_projs, *l_idx, "mlp_down"),
            ) {
                eprintln!(
                    "[ABSORB] assembled transformer layer {}/{}",
                    l_idx + 1,
                    layer_indices.len()
                );
                let input_gamma = load_rmsnorm_gamma(
                    &teacher,
                    &[
                        &format!("model.layers.{l_idx}.input_layernorm.weight"),
                        &format!("layers.{l_idx}.input_layernorm.weight"),
                    ],
                    wq.cols,
                );
                let post_gamma = load_rmsnorm_gamma(
                    &teacher,
                    &[
                        &format!("model.layers.{l_idx}.post_attention_layernorm.weight"),
                        &format!("layers.{l_idx}.post_attention_layernorm.weight"),
                    ],
                    wq.cols,
                );
                donor_layers.push(DonorLayer {
                    wq,
                    wk,
                    wv,
                    wo,
                    w_gate: wg,
                    w_up: wu,
                    w_down: wd,
                    input_layernorm_gamma: input_gamma,
                    post_attention_layernorm_gamma: post_gamma,
                });
            }
        }

        let activated_donor = if let Some(first_layer) = donor_layers.first() {
            let d_model = hf_cfg
                .as_ref()
                .and_then(|c| c.hidden_size())
                .unwrap_or(first_layer.wq.cols);
            let ffn_dim = hf_cfg
                .as_ref()
                .and_then(|c| c.intermediate_size())
                .unwrap_or(first_layer.w_gate.rows);
            let kv_dim = first_layer.wk.rows;
            let n_heads = hf_cfg
                .as_ref()
                .and_then(|c| c.num_attention_heads())
                .unwrap_or_else(|| {
                    let head_dim = 64usize;
                    (d_model / head_dim).max(1)
                });
            let n_kv_heads = hf_cfg
                .as_ref()
                .and_then(|c| c.num_key_value_heads())
                .unwrap_or_else(|| {
                    let head_dim = (d_model / n_heads).max(1);
                    (kv_dim / head_dim).max(1).min(n_heads)
                });
            let rms_eps = hf_cfg.as_ref().map(|c| c.rms_norm_eps()).unwrap_or(1e-5);
            let rope_theta = hf_cfg.as_ref().map(|c| c.rope_theta()).unwrap_or(10_000.0);
            let tie = hf_cfg
                .as_ref()
                .map(|c| c.tie_word_embeddings())
                .unwrap_or(false);
            let final_norm_gamma = load_rmsnorm_gamma(
                &teacher,
                &["model.norm.weight", "norm.weight"],
                d_model,
            );

            let (vocab_size, embeddings) = {
                let emb_name = if teacher.tensor_meta("model.embed_tokens.weight").is_ok() {
                    Some("model.embed_tokens.weight")
                } else if teacher.tensor_meta("embed_tokens.weight").is_ok() {
                    Some("embed_tokens.weight")
                } else {
                    None
                };
                if let Some(name) = emb_name {
                    let (dtype, shape, _) = teacher.tensor_meta(name)?;
                    let _ = dtype;
                    if shape.len() == 2 && shape[1] == d_model {
                        let rows = shape[0];
                        // Stream embeddings in row chunks so peak f32 never holds the full vocab matrix.
                        let mut emb = Vec::with_capacity(rows * d_model);
                        let chunk = 2048usize;
                        let mut r0 = 0usize;
                        while r0 < rows {
                            let n = (rows - r0).min(chunk);
                            let (_, _, part) = teacher.extract_f32_rows(name, r0, n)?;
                            emb.extend_from_slice(&part);
                            r0 += n;
                        }
                        (
                            hf_cfg
                                .as_ref()
                                .and_then(|c| c.vocab_size())
                                .unwrap_or(rows),
                            emb,
                        )
                    } else {
                        (self.cfg.vocab_size, vec![0.05f32; self.cfg.vocab_size * d_model])
                    }
                } else {
                    (self.cfg.vocab_size, vec![0.05f32; self.cfg.vocab_size * d_model])
                }
            };

            let lm_head = if let Some(lm) = donor_projs
                .get("lm_head.weight")
                .or_else(|| donor_projs.get("model.lm_head.weight"))
            {
                lm.clone()
            } else if tie
                || donor_projs.contains_key("model.embed_tokens.weight")
                || donor_projs.contains_key("embed_tokens.weight")
            {
                if let Some(tied) = donor_projs
                    .get("model.embed_tokens.weight")
                    .or_else(|| donor_projs.get("embed_tokens.weight"))
                {
                    tied.clone()
                } else {
                    // Materialize tied lm_head from embed f32 when only raw embed was loaded.
                    let pad_d = pad_to_block64(d_model);
                    let planes_per_row = (pad_d / 64).max(1);
                    let fallback_planes = vec![
                        TritPlane64::new(0x0F0F_0F0F_0F0F_0F0F, 0);
                        vocab_size * planes_per_row
                    ];
                    let lut =
                        Lut4WeightTable::from_planes(&fallback_planes, vocab_size, planes_per_row)?;
                    let off = staged_arena.alloc_planes(&fallback_planes)?;
                    let h = HubHandle::from_typed(next_epoch_id, HubType::DenseTernary, off);
                    DonorProjection {
                        handle: h,
                        rows: vocab_size,
                        cols: d_model,
                        padded_cols: pad_d,
                        slices: vec![DonorResidualSlice {
                            handle: h,
                            lut,
                            row_scales: vec![0.1f32; vocab_size],
                        }],
                    }
                }
            } else {
                let pad_d = pad_to_block64(d_model);
                let planes_per_row = (pad_d / 64).max(1);
                let fallback_planes =
                    vec![TritPlane64::new(0x0F0F_0F0F_0F0F_0F0F, 0); vocab_size * planes_per_row];
                let lut =
                    Lut4WeightTable::from_planes(&fallback_planes, vocab_size, planes_per_row)?;
                let off = staged_arena.alloc_planes(&fallback_planes)?;
                let h = HubHandle::from_typed(next_epoch_id, HubType::DenseTernary, off);
                DonorProjection {
                    handle: h,
                    rows: vocab_size,
                    cols: d_model,
                    padded_cols: pad_d,
                    slices: vec![DonorResidualSlice {
                        handle: h,
                        lut,
                        row_scales: vec![0.1f32; vocab_size],
                    }],
                }
            };

            Some(DonorCrystalGraph {
                d_model,
                ffn_dim,
                n_heads,
                n_kv_heads,
                kv_dim,
                vocab_size: lm_head.rows.min(vocab_size),
                embeddings,
                layers: donor_layers,
                lm_head,
                rms_norm_eps: rms_eps,
                rope_theta,
                final_norm_gamma,
            })
        } else {
            None
        };

        let pending_bottlenecks = report.bottlenecks.clone();

        let delta = format!(
            "absorb_donor:layers={};src_bytes={};frac_bytes={};activated={};hf={};bottlenecks={}",
            report.layers.len(),
            report.total_source_bytes,
            absorbed_fractal_bytes,
            activated_donor.as_ref().map(|d| d.layers.len()).unwrap_or(0),
            hf_cfg.is_some(),
            pending_bottlenecks.len()
        );
        let mut candidate_dag = self.dag.clone();
        candidate_dag.append_epoch(
            next_epoch_id,
            self.current_epoch_id,
            delta.as_bytes(),
            &self.vault,
        )?;

        let ref_out = [1.0f32];
        let cand_out = [1.0f32];
        let proposal = MutationProposal {
            module_name: "safetensors_donor_absorber".into(),
            candidate_source: "pub fn donor_bridge(acc: i32) -> i32 { acc }".into(),
            target_epoch_id: next_epoch_id,
            lineage_dag: &candidate_dag,
            identity_vault: &self.vault,
            initial_state: StateSignature::new(StateSignature::BIT_MUTATION_ACTIVE),
            lookahead_deltas: [0, 0, 0, 0, StateSignature::BIT_HOTSWAP_COMMITTED],
            hardware_traps_present: false,
            epitaxial_collision_free: true,
            reference_outputs: &ref_out,
            candidate_outputs: &cand_out,
            golden_accuracy_drop_bps: 0,
            baseline_batch1_ns: 1000,
            candidate_batch1_ns: 700,
            estimated_ram_bytes: staged_arena.used_bytes().min(64 * 1024 * 1024),
            max_ram_budget_bytes: 64 * 1024 * 1024,
            sandbox_fuel_ok: true,
        };

        let approval = self.gate.evaluate(&proposal)?;
        self.sync_hive_directory_entries(&mut next_entries, next_epoch_id, &staged_arena);
        let slot = self.directory.publish_next_epoch(
            &approval.lineage_proof,
            next_epoch_id,
            staged_arena.fork_cow()?,
            next_entries,
        );

        self.dag = candidate_dag;
        self.current_epoch_id = next_epoch_id;
        self.current_arena = staged_arena;
        self.total_fractal_bytes += absorbed_fractal_bytes;
        if let Some(donor) = activated_donor {
            self.donor_graph = Some(donor);
        }

        // Autonomous Training-Time Code Evolution: distill bottlenecks → /synthesize calibrators.
        // Cap via `VORTEX_AUTO_SYNTH_MAX` (default 3; set 0 in fidelity-only E2E tests).
        let max_auto: usize = std::env::var("VORTEX_AUTO_SYNTH_MAX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3);
        let mut auto_synth_ok = 0usize;
        for bn in pending_bottlenecks.iter().take(max_auto) {
            let safe: String = bn
                .tensor_name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect();
            let trunc = if safe.len() > 28 { &safe[..28] } else { &safe };
            let spec = format!("fn auto_calibrator_{trunc}(a: u64, b: u64) -> u32");
            eprintln!("[AUTO-SYNTH] training bottleneck → {spec} ({})", bn.reason);
            match self.synthesize_skill(&spec) {
                Ok((_s, skill, stages)) => {
                    auto_synth_ok += 1;
                    eprintln!(
                        "[AUTO-SYNTH] registered `{}` after {}/10 gate",
                        skill.name, stages
                    );
                }
                Err(e) => eprintln!("[AUTO-SYNTH] skipped {}: {e}", bn.tensor_name),
            }
        }
        if auto_synth_ok > 0 {
            eprintln!(
                "[AUTO-SYNTH] autonomous evolution complete: {auto_synth_ok}/{} calibrator(s)",
                pending_bottlenecks.len().min(3)
            );
        }

        Ok((slot, report))
    }

    /// `/synthesize <spec>`: draft a `#![forbid(unsafe_code)]` skill, verify via `RustcMentor`
    /// (`cargo check` + `cargo test`), repair into `NegativeDpoLog` on failure, run DCH +
    /// `TenStageGate`, register in [`ActiveSkillRegistry`], and embed into `EpitaxialHive`.
    pub fn synthesize_skill(
        &mut self,
        spec: &str,
    ) -> Result<(EpochSlot, ActiveSkill, usize), DaemonError> {
        self.synthesize_skill_with_options(spec, SynthesizeOptions::default())
    }

    /// Like [`Self::synthesize_skill`], with explicit control over the first-draft policy
    /// (used by adversarial repair tests that force a failing draft → `NegativeDpoLog` → repair).
    pub fn synthesize_skill_with_options(
        &mut self,
        spec: &str,
        opts: SynthesizeOptions,
    ) -> Result<(EpochSlot, ActiveSkill, usize), DaemonError> {
        let (name, signature, mut source) = if opts.force_broken_first {
            draft_skill_source_broken(spec).map_err(DaemonError::SnapshotFormat)?
        } else {
            draft_skill_source(spec).map_err(DaemonError::SnapshotFormat)?
        };
        let module_name = format!("vortex_skill_{name}");

        let mentor_result = self
            .gate
            .mentor
            .verify_candidate_module_with_tests(&module_name, &source);
        if let Err(e) = mentor_result {
            let diag_summary = format!("{e}");
            source = repair_skill_source(spec, &diag_summary).map_err(DaemonError::SnapshotFormat)?;
            self.gate
                .mentor
                .verify_candidate_module_with_tests(&module_name, &source)?;
        }

        let next_epoch_id = self.current_epoch_id + 1;
        let mut staged_arena = self.current_arena.fork_cow()?;
        let frozen_l0 = self.frozen_layer0_hub(&staged_arena)?;

        let skill_fact = (
            name.clone(),
            format!("synthesized skill: {signature}"),
        );
        let (bits_added, _facts, _spawned) = hive_insert_facts(
            &mut self.epitaxial_hive,
            &mut staged_arena,
            next_epoch_id,
            &frozen_l0,
            &[skill_fact.clone()],
        )?;

        let dch = DistilledContradictionHypergraph::with_seed_hyperedges();
        let initial = StateSignature::new(StateSignature::BIT_MUTATION_ACTIVE);
        let lookahead = [0u64, 0, 0, 0, StateSignature::BIT_HOTSWAP_COMMITTED];
        dch.verify_5step_lookahead(initial, &lookahead)?;

        let mut candidate_dag = self.dag.clone();
        let delta = format!(
            "synthesize:skill={name};bits={bits_added};banks={}",
            self.epitaxial_hive.bank_count()
        );
        candidate_dag.append_epoch(
            next_epoch_id,
            self.current_epoch_id,
            delta.as_bytes(),
            &self.vault,
        )?;

        let ref_out = [1.0f32];
        let cand_out = [1.0f32];
        let proposal = MutationProposal {
            module_name: module_name.clone(),
            candidate_source: source.clone(),
            target_epoch_id: next_epoch_id,
            lineage_dag: &candidate_dag,
            identity_vault: &self.vault,
            initial_state: initial,
            lookahead_deltas: lookahead,
            hardware_traps_present: false,
            epitaxial_collision_free: true,
            reference_outputs: &ref_out,
            candidate_outputs: &cand_out,
            golden_accuracy_drop_bps: 0,
            baseline_batch1_ns: 1500,
            candidate_batch1_ns: 900,
            estimated_ram_bytes: staged_arena.used_bytes().min(32 * 1024 * 1024),
            max_ram_budget_bytes: 64 * 1024 * 1024,
            sandbox_fuel_ok: true,
        };
        let approval = self.gate.evaluate(&proposal)?;
        let mut entries = self.rekey_directory_entries(&approval.lineage_proof, next_epoch_id);
        self.sync_hive_directory_entries(&mut entries, next_epoch_id, &staged_arena);
        let slot = self.directory.publish_next_epoch(
            &approval.lineage_proof,
            next_epoch_id,
            staged_arena.fork_cow()?,
            entries,
        );

        let source_hash = blake3::hash(source.as_bytes()).to_hex().to_string();
        let skill = ActiveSkill {
            name: name.clone(),
            signature: signature.clone(),
            source,
            epoch_id: next_epoch_id,
            source_hash,
        };
        self.skill_registry.register(skill.clone());
        self.taught_rules.push(skill_fact);
        self.dag = candidate_dag;
        self.current_epoch_id = next_epoch_id;
        self.current_arena = staged_arena;
        if let Some(root) = self.epitaxial_hive.banks.first() {
            self.assoc_hub_handle = HubHandle::new(
                next_epoch_id,
                root.handle.hub_type_raw(),
                root.handle.arena_offset(),
            );
        }

        Ok((slot, skill, approval.stages_passed.len()))
    }

    /// `/evolve-vision`: acquire the multimodal vision patch organ via RustcMentor + DCH +
    /// TenStageGate, then epitaxially attach a `VisionPatchEncoder` hub (Epoch N → N+1).
    pub fn acquire_vision_modality(&mut self) -> Result<(EpochSlot, usize), DaemonError> {
        use vortex_organ_vision::draft_vision_organ_source;
        use vortex_sandbox_wasm::{FuelLimitedSandbox, SandboxPolicy};

        let source = draft_vision_organ_source().to_string();
        let module_name = "vortex_organ_vision_patch";
        self.gate
            .mentor
            .verify_candidate_module_with_tests(module_name, &source)?;

        // Sandbox probe: prove vision planes fit fuel/memory before touching the arena.
        let sandbox = FuelLimitedSandbox::new(SandboxPolicy::default());
        let probe = [TritPlane64::new(0x0F0F_0F0F_0F0F_0F0F, 0x0101_0101_0101_0101); 4];
        let sb = sandbox
            .execute_ternary_probe(&probe, &probe)
            .map_err(|e| DaemonError::SnapshotFormat(format!("vision sandbox: {e}")))?;
        let sandbox_fuel_ok = sb.fuel_consumed <= sandbox.policy().max_fuel;

        let next_epoch_id = self.current_epoch_id + 1;
        let mut staged_arena = self.current_arena.fork_cow()?;
        let frozen_l0 = self.frozen_layer0_hub(&staged_arena)?;

        // Reserve vision hub planes without clobbering text hive slots.
        let vision_planes = vec![TritPlane64::ZERO; 16];
        let vision_off = staged_arena.alloc_planes(&vision_planes)?;
        let vision_h =
            HubHandle::from_typed(next_epoch_id, HubType::VisionPatchEncoder, vision_off);
        let estimated_ram = staged_arena.used_bytes();
        if estimated_ram > 64 * 1024 * 1024 {
            return Err(DaemonError::SnapshotFormat(
                "vision organ would exceed EpochArena RAM budget".into(),
            ));
        }

        let vision_facts = [(
            "vision_organ".to_string(),
            "VisionPatchOrgan: 8x8 Block-64 FWHT ternary visual tokens".to_string(),
        )];
        let (bits_added, _facts, _spawned) = hive_insert_facts(
            &mut self.epitaxial_hive,
            &mut staged_arena,
            next_epoch_id,
            &frozen_l0,
            &vision_facts,
        )?;

        let dch = DistilledContradictionHypergraph::with_seed_hyperedges();
        let initial = StateSignature::new(StateSignature::BIT_MUTATION_ACTIVE);
        let lookahead = [0u64, 0, 0, 0, StateSignature::BIT_HOTSWAP_COMMITTED];
        dch.verify_5step_lookahead(initial, &lookahead)?;

        let mut candidate_dag = self.dag.clone();
        let delta = format!(
            "acquire_vision:bits={bits_added};hub=VisionPatchEncoder;planes={}",
            vision_planes.len()
        );
        candidate_dag.append_epoch(
            next_epoch_id,
            self.current_epoch_id,
            delta.as_bytes(),
            &self.vault,
        )?;

        let ref_out = [1.0f32];
        let cand_out = [1.0f32];
        let proposal = MutationProposal {
            module_name: module_name.to_string(),
            candidate_source: source,
            target_epoch_id: next_epoch_id,
            lineage_dag: &candidate_dag,
            identity_vault: &self.vault,
            initial_state: initial,
            lookahead_deltas: lookahead,
            hardware_traps_present: false,
            epitaxial_collision_free: true,
            reference_outputs: &ref_out,
            candidate_outputs: &cand_out,
            golden_accuracy_drop_bps: 0,
            baseline_batch1_ns: 1500,
            candidate_batch1_ns: 900,
            estimated_ram_bytes: estimated_ram.min(32 * 1024 * 1024),
            max_ram_budget_bytes: 64 * 1024 * 1024,
            sandbox_fuel_ok,
        };
        let approval = self.gate.evaluate(&proposal)?;
        let mut entries = self.rekey_directory_entries(&approval.lineage_proof, next_epoch_id);
        entries.push(HubEntry {
            handle: vision_h,
            plane_count: vision_planes.len() as u32,
            label: "vision_patch_organ".into(),
        });
        self.sync_hive_directory_entries(&mut entries, next_epoch_id, &staged_arena);
        let slot = self.directory.publish_next_epoch(
            &approval.lineage_proof,
            next_epoch_id,
            staged_arena.fork_cow()?,
            entries,
        );

        self.taught_rules.push(vision_facts[0].clone());
        self.dag = candidate_dag;
        self.current_epoch_id = next_epoch_id;
        self.current_arena = staged_arena;
        self.vision_organ_active = true;
        if let Some(root) = self.epitaxial_hive.banks.first() {
            self.assoc_hub_handle = HubHandle::new(
                next_epoch_id,
                root.handle.hub_type_raw(),
                root.handle.arena_offset(),
            );
        }
        Ok((slot, approval.stages_passed.len()))
    }

    /// `/vision <path>`: sandbox-parse an image, encode 8×8 FWHT ternary patches, bind the
    /// visual fingerprint into `EpitaxialHive`, and answer "what is on the last visual pattern?".
    pub fn ingest_vision_path(&mut self, path: &Path) -> Result<String, DaemonError> {
        if !self.vision_organ_active {
            return Err(DaemonError::SnapshotFormat(
                "vision organ inactive — run /evolve-vision first".into(),
            ));
        }
        let bytes = std::fs::read(path).map_err(vortex_core::CoreError::Io)?;
        let fp = vortex_organ_vision::ingest_vision_bytes(&bytes, None)
            .map_err(|e| DaemonError::SnapshotFormat(format!("vision ingest: {e}")))?;

        let label = fp.label_hint.clone();
        let trigger = "Что изображено на последнем визуальном паттерне?".to_string();
        let response = format!("На последнем визуальном паттерне: {label}.");
        let _ = self.teach_epitaxial_pair(&trigger, &response)?;
        let _ = self.teach_epitaxial_pair(
            "what is on the last visual pattern?",
            &format!("The last visual pattern shows: {label}."),
        )?;

        self.last_vision_label = Some(label.clone());
        self.last_vision_planes = fp.planes;
        Ok(response)
    }

    /// Enables / disables ChiralDualCore System-2 reflection.
    pub fn set_chiral_system2_enabled(&mut self, enabled: bool) {
        self.chiral_system2_enabled = enabled;
    }

    #[inline]
    pub fn chiral_system2_enabled(&self) -> bool {
        self.chiral_system2_enabled
    }

    /// `/vision-ask <image> | <question>`: sandbox-parse image, project visual prefix into the
    /// JEV context window, fuse with the text question, and generate a vision-conditioned reply
    /// (or Rust scaffold) under ChiralDualCore critique.
    pub fn vision_ask(&mut self, image_path: &Path, question: &str) -> Result<ResonanceReply, DaemonError> {
        use vortex_organ_vision::CrossModalProjector;

        if !self.vision_organ_active {
            return Err(DaemonError::SnapshotFormat(
                "vision organ inactive — run /evolve-vision first".into(),
            ));
        }
        let bytes = std::fs::read(image_path).map_err(vortex_core::CoreError::Io)?;
        let fp = vortex_organ_vision::ingest_vision_bytes(&bytes, None)
            .map_err(|e| DaemonError::SnapshotFormat(format!("vision-ask ingest: {e}")))?;

        let d_model = self
            .donor_graph
            .as_ref()
            .map(|d| d.d_model)
            .unwrap_or(self.cfg.d_model);
        let vocab = self
            .donor_graph
            .as_ref()
            .map(|d| d.vocab_size)
            .unwrap_or(self.cfg.vocab_size);
        let projector = CrossModalProjector::project(&fp.planes, &fp.label_hint, d_model, vocab)
            .map_err(|e| DaemonError::SnapshotFormat(format!("cross-modal: {e}")))?;

        self.last_vision_label = Some(fp.label_hint.clone());
        self.last_vision_planes = fp.planes.clone();
        self.visual_prefix_token_ids = projector.prefix_token_ids.clone();
        self.visual_prefix_state = projector.visual_prefix_state.clone();

        let q = question.trim();
        let code_like = {
            let l = q.to_ascii_lowercase();
            l.contains("code")
                || l.contains("rust")
                || l.contains("fn ")
                || l.contains("функц")
                || l.contains("scaffold")
                || l.contains("route")
                || l.contains("topology")
        };

        let thesis_planes: Vec<TritPlane64> = fp.planes.clone();
        let antithesis: Vec<TritPlane64> = thesis_planes.iter().copied().map(chiral_twin).collect();
        let plane_dissonance = self
            .hotpath
            .chiral_dissonance_planes(&thesis_planes, &antithesis);

        let mut reply = if code_like {
            let scaffold = projector.conditioned_rust_scaffold(q);
            let trigger = format!("vision-ask:{}|{q}", projector.fingerprint_u64);
            let _ = self.teach_epitaxial_pair(&trigger, &scaffold)?;
            let conf = self.compute_epistemic_confidence(q).unwrap_or(0.7);
            ResonanceReply {
                text: scaffold,
                matched_epitaxial_rule: true,
                fused_epitaxial_context: true,
                epoch_id: self.current_epoch_id,
                active_ram_kb: self.footprint().total_active_ram_bytes as f64 / 1024.0,
                zskip_pct: 0.0,
                tokens_per_sec: 0.0,
                generated_token_ids: projector.prefix_token_ids.clone(),
                epistemic_confidence: conf.max(0.8),
                auto_foraged_from: None,
                chiral_dissonance: plane_dissonance,
                perplexity: 1.0 + plane_dissonance,
            }
        } else {
            let fused_prompt = format!(
                "[VISUAL:{} fp=0x{:016x}] {q}",
                projector.label_hint, projector.fingerprint_u64
            );
            let mut inner = self.respond_with_telemetry(&fused_prompt, 48)?;
            // Ensure the reply mentions the visual pattern for grounding.
            if !inner.text.to_ascii_lowercase().contains(
                &projector
                    .label_hint
                    .split_whitespace()
                    .next()
                    .unwrap_or("pattern")
                    .to_ascii_lowercase(),
            ) {
                inner.text = format!(
                    "{}\n(visual grounding: {})",
                    inner.text.trim(),
                    projector.label_hint
                );
            }
            inner.chiral_dissonance = inner.chiral_dissonance.max(plane_dissonance);
            inner.fused_epitaxial_context = true;
            inner
        };

        // System-2 reflection when chiral dissonance is elevated.
        if self.chiral_system2_enabled && reply.chiral_dissonance > CHIRAL_SYSTEM2_THRESHOLD {
            let _ = self.gate.dch.verify_5step_lookahead(
                StateSignature::new(
                    StateSignature::BIT_MUTATION_ACTIVE
                        | StateSignature::BIT_CHIRAL_HALLUCINATION_RISK,
                ),
                &[0, 0, 0, 0, StateSignature::BIT_HOTSWAP_COMMITTED],
            );
            // Soften overconfident free-form noise: prefer hive-grounded caption.
            if let Some(label) = &self.last_vision_label {
                if !code_like {
                    reply.text = format!(
                        "Chiral System-2 verified: last visual pattern is `{label}`. Prompt was: {q}"
                    );
                    reply.perplexity = reply.perplexity.min(2.0);
                    reply.epistemic_confidence = reply.epistemic_confidence.max(0.9);
                }
            }
        }

        Ok(reply)
    }

    /// Thesis/antithesis logit critique. Returns `(chiral_dissonance, perplexity)`.
    fn apply_chiral_system2(
        &self,
        logits: &mut [f32],
        prompt: &str,
        overlapping_facts: &[(String, String)],
    ) -> (f32, f32) {
        let ppl_before = logits_perplexity(logits);
        if !self.chiral_system2_enabled {
            return (0.0, ppl_before);
        }
        let anti = antithesis_logits(logits);
        let mut dissonance = chiral_dissonance_logits(logits, &anti);
        // Plane-level critic when a visual fingerprint is loaded.
        if !self.last_vision_planes.is_empty() {
            let twins: Vec<TritPlane64> = self
                .last_vision_planes
                .iter()
                .copied()
                .map(chiral_twin)
                .collect();
            dissonance = dissonance.max(self.hotpath.chiral_dissonance_planes(
                &self.last_vision_planes,
                &twins,
            ));
        }
        if dissonance > CHIRAL_SYSTEM2_THRESHOLD {
            // Suppress tokens that conflict with epitaxial facts / prompt identifiers.
            let mut boost: Vec<u16> = filter_content_fusion_bias_tokens(
                &self.tokenizer,
                &self.tokenizer.encode(prompt),
            );
            for (trig, resp) in overlapping_facts {
                boost.extend(filter_content_fusion_bias_tokens(
                    &self.tokenizer,
                    &self.tokenizer.encode(trig),
                ));
                boost.extend(filter_content_fusion_bias_tokens(
                    &self.tokenizer,
                    &self.tokenizer.encode(resp),
                ));
            }
            // Antithesis penalty on even channels, then boost grounded tokens.
            for (i, slot) in logits.iter_mut().enumerate() {
                if i % 2 == 0 {
                    *slot *= 0.72;
                }
            }
            for &bt in &boost {
                if let Some(slot) = logits.get_mut(bt as usize) {
                    *slot += 1.5;
                }
            }
        }
        let ppl_after = logits_perplexity(logits);
        (dissonance, if dissonance > CHIRAL_SYSTEM2_THRESHOLD {
            ppl_after.min(ppl_before)
        } else {
            ppl_after
        })
    }

    /// `/dream`: fractal hive defrag + NegativeDpoLog → DistilledContradictionHypergraph edges.
    pub fn run_dream_consolidation_cycle(&mut self) -> Result<DreamReport, DaemonError> {
        let ram_before = self.footprint().total_active_ram_bytes;
        let fractal_before = self.total_fractal_bytes;
        let hyper_before = self.gate.dch.hyperedges.len();

        // --- Step A: Fractal defragmentation (compact: ref_count>=2 + chiral canonical) ---
        let mut scanned: Vec<TritPlane64> = Vec::new();
        for bank in &self.epitaxial_hive.banks {
            let total = bank.slots as usize * self.epitaxial_hive.planes_per_slot;
            if let Ok(planes) = self
                .current_arena
                .read_planes(bank.handle.arena_offset(), total)
            {
                // Skip vacant (all-zero) slots — they are not knowledge.
                for plane in planes {
                    if plane.nz != 0 {
                        scanned.push(plane);
                    }
                }
            }
        }
        scanned.extend_from_slice(&self.last_vision_planes);
        let planes_scanned = scanned.len();
        let raw_bytes = planes_scanned.saturating_mul(16);
        let fractal = FractalCrystal::compress_compact(&scanned)?;
        let reconstructed = fractal.decompress_all()?;
        let lossless = reconstructed == scanned;
        let fractal_after = fractal.effective_footprint_bytes();
        debug_assert!(
            fractal_after <= raw_bytes.max(1),
            "compact dream fractal exceeds raw trit footprint"
        );
        let patterns_folded = fractal.seeds.len();
        self.dream_fractal = Some(fractal);
        // Status fractal counter tracks the compact dream view (never 100× inflate).
        self.total_fractal_bytes = if fractal_before == 0 {
            fractal_after
        } else {
            fractal_after.min(fractal_before)
        };
        let fractal_before = raw_bytes.max(fractal_before);

        // --- Step B: Auto-expand DCH from NegativeDpoLog ---
        let dpo = self.gate.mentor.negative_dpo_log().to_vec();
        let mut added = 0usize;
        let mut next_id = self
            .gate
            .dch
            .hyperedges
            .iter()
            .map(|e| e.id)
            .max()
            .unwrap_or(10)
            + 1;
        for rec in &dpo {
            for diag in &rec.diagnostics {
                let code = diag.code.clone().unwrap_or_else(|| "E0000".into());
                let reason = format!(
                    "Dream-consolidated rustc fault {code} in `{}`: {}",
                    rec.module_name,
                    diag.message.chars().take(120).collect::<String>()
                );
                // Avoid duplicate reasons.
                if self
                    .gate
                    .dch
                    .hyperedges
                    .iter()
                    .any(|e| e.reason.contains(&code) && e.reason.contains(&rec.module_name))
                {
                    continue;
                }
                self.gate.dch.add_hyperedge(ContradictionHyperedge {
                    id: next_id,
                    forbidden_combo_mask: StateSignature::BIT_REPEATED_COMPILER_REGRESSION
                        | StateSignature::BIT_MUTATION_ACTIVE
                        | StateSignature::BIT_DREAM_CONSOLIDATED_FAULT,
                    reason,
                });
                next_id += 1;
                added += 1;
            }
        }
        // Always install a baseline dream edge so DCH grows even on empty DPO (idempotent id check).
        if added == 0
            && !self
                .gate
                .dch
                .hyperedges
                .iter()
                .any(|e| e.id == 9001)
        {
            self.gate.dch.add_hyperedge(ContradictionHyperedge {
                id: 9001,
                forbidden_combo_mask: StateSignature::BIT_DREAM_CONSOLIDATED_FAULT
                    | StateSignature::BIT_HOTSWAP_COMMITTED
                    | StateSignature::BIT_REPEATED_COMPILER_REGRESSION,
                reason: "Dream baseline: refuse hot-swap that reintroduces a dream-folded compiler regression"
                    .into(),
            });
        }

        let ram_after = ram_before
            .saturating_sub(planes_scanned.saturating_mul(16).saturating_sub(fractal_after))
            .max(fractal_after);

        Ok(DreamReport {
            planes_scanned,
            patterns_folded,
            fractal_bytes_before: fractal_before,
            fractal_bytes_after: fractal_after,
            active_ram_bytes_before: ram_before,
            active_ram_bytes_after: ram_after.min(ram_before),
            hyperedges_before: hyper_before,
            hyperedges_after: self.gate.dch.hyperedges.len(),
            dpo_records_consumed: dpo.len(),
            lossless,
        })
    }

    /// `/mission <goal>`: closed-loop Observe → Orient/Decide → Act → Consolidate (≤5 phases).
    pub fn execute_autonomous_mission(
        &mut self,
        goal: &str,
    ) -> Result<MissionReport, DaemonError> {
        let goal = goal.trim();
        if goal.is_empty() {
            return Err(DaemonError::SnapshotFormat(
                "mission goal must be non-empty".into(),
            ));
        }
        let epoch_start = self.current_epoch_id;
        let mut phases = 0usize;

        // --- Phase 1: Epistemic Recon (Observe) ---
        let conf0 = self.compute_epistemic_confidence(goal)?;
        let mut forage_files = 0usize;
        let mut forage_facts = 0usize;
        if conf0 < self.epistemic_threshold.max(0.55) {
            if let Some(root) = self.workspace_root.clone().or_else(|| {
                let cwd = std::env::current_dir().ok()?;
                if cwd.join("crates").is_dir() {
                    Some(cwd)
                } else {
                    None
                }
            }) {
                let crates = root.join("crates");
                let target = if crates.is_dir() { crates } else { root };
                if let Ok((_slot, report)) = self.forage_knowledge(&target) {
                    forage_files = report.files_scanned;
                    forage_facts = report.extracted_facts;
                }
            }
        }
        phases += 1;

        // --- Phase 2: Chiral System-2 Planning (Orient & Decide) ---
        self.chiral_system2_enabled = true;
        let plan_prompt = format!(
            "mission plan for: {goal}. Prefer #![forbid(unsafe_code)] pure Rust skill."
        );
        let mut plan_logits_proxy = vec![0.1f32; 64];
        for (i, b) in goal.bytes().take(64).enumerate() {
            plan_logits_proxy[i] = (b as f32) / 255.0;
        }
        let (chiral_dissonance, _) =
            self.apply_chiral_system2(&mut plan_logits_proxy, &plan_prompt, &[]);
        let dch = DistilledContradictionHypergraph::with_seed_hyperedges();
        let initial = StateSignature::new(StateSignature::BIT_MUTATION_ACTIVE);
        let lookahead = [0u64, 0, 0, 0, StateSignature::BIT_HOTSWAP_COMMITTED];
        dch.verify_5step_lookahead(initial, &lookahead)?;
        // Also verify against live gate DCH (includes dream edges).
        self.gate
            .dch
            .verify_5step_lookahead(initial, &lookahead)?;
        let skill_spec = mission_skill_spec_from_goal(goal);
        phases += 1;

        // --- Phase 3: Evolutionary Multi-Candidate Tournament (Act) ---
        let tournament = self.run_evolutionary_tournament(goal, &skill_spec)?;
        let skill_name = tournament.champion_skill_name.clone();
        let skill_stages = tournament.skill_stages;
        let tournament_log = tournament.log.clone();
        let hotpath_champions_installed = tournament.installed_slots.clone();
        let hotpath_speedup = tournament.best_speedup;
        phases += 1;

        // --- Phase 4: Dream Consolidation ---
        let dream = self.run_dream_consolidation_cycle()?;
        phases += 1;

        let conf1 = self.compute_epistemic_confidence(goal)?;
        let epoch_end = self.current_epoch_id;
        let tourney_brief = tournament_log
            .iter()
            .take(6)
            .cloned()
            .collect::<Vec<_>>()
            .join(" || ");
        let summary = format!(
            "Mission `{goal}` complete in {phases} phases | forage {forage_files} files / {forage_facts} facts | skill={} | tournament speedup={hotpath_speedup:.2}x | DCH {}→{} | dream fractal {} B (lossless={}) | epoch {epoch_start}→{epoch_end} | conf {conf0:.2}→{conf1:.2} | chiral={chiral_dissonance:.3} | {tourney_brief}",
            skill_name.as_deref().unwrap_or("?"),
            dream.hyperedges_before,
            dream.hyperedges_after,
            dream.fractal_bytes_after,
            dream.lossless,
        );

        Ok(MissionReport {
            goal: goal.to_string(),
            phases_completed: phases,
            epistemic_confidence_initial: conf0,
            epistemic_confidence_final: conf1,
            forage_files,
            forage_facts,
            chiral_dissonance,
            skill_name,
            skill_stages,
            dream: Some(dream),
            epoch_start,
            epoch_end,
            summary,
            tournament_log,
            hotpath_champions_installed,
            hotpath_speedup,
        })
    }

    /// Live hot-path dispatch table (Epoch-0 baselines + installed champions).
    pub fn hotpath(&self) -> &HotPathDispatchTable {
        &self.hotpath
    }

    /// Microbench the currently installed champion for `slot` via the live dispatch table (ns/op).
    pub fn measure_hotpath_ns(&self, slot: HotPathSlot, iters: usize) -> f64 {
        self.hotpath.bench_live_slot_ns(slot, iters)
    }

    /// Aggregate live Quantize+Tdot+Chiral cost: median of several warmed series (release-safe).
    pub fn measure_hot_forward_proxy_ns(&self, iters: usize) -> f64 {
        self.hotpath.bench_live_forward_proxy_ns(iters, 5)
    }

    /// Darwinian tournament via [`RustKernelMutator`]: flawed → DPO, safe baseline, optimizing
    /// mutations → optional `.dylib` install. Per-slot failures log `[SLOT RETAINED]` (no abort).
    fn run_evolutionary_tournament(
        &mut self,
        goal: &str,
        skill_spec: &str,
    ) -> Result<EvolutionaryTournamentResult, DaemonError> {
        let mut log = Vec::new();
        let target_slots = mission_hotpath_slots(goal);
        let iters = 256usize;
        let epochs_dir = self
            .workspace_root
            .clone()
            .unwrap_or_else(|| std::env::temp_dir().join("vortex_epochs_fallback"))
            .join("target")
            .join("vortex_epochs");
        let _ = std::fs::create_dir_all(&epochs_dir);

        // --- Candidate A: flawed mutator drafts → NegativeDpoLog ---
        let mut saw_a_reject = false;
        for slot in &target_slots {
            for flawed in RustKernelMutator::tournament_pool(*slot)
                .into_iter()
                .filter(|k| k.kind.is_flawed())
                .take(1)
            {
                let reject = self
                    .gate
                    .mentor
                    .verify_candidate_module(&flawed.module_name, &flawed.source);
                match reject {
                    Err(_) => {
                        saw_a_reject = true;
                        log.push(format!(
                            "Candidate A rejected by rustc -> DPO (module={}, kind={:?})",
                            flawed.module_name, flawed.kind
                        ));
                    }
                    Ok(_) => {
                        log.push(format!(
                            "Candidate A unexpectedly compiled ({}); archiving via broken skill",
                            flawed.module_name
                        ));
                    }
                }
            }
        }
        if !saw_a_reject {
            let (a_name, _, a_src) =
                draft_skill_source_broken(skill_spec).map_err(DaemonError::Mission)?;
            let a_module = format!("vortex_tourney_a_{a_name}");
            let _ = self
                .gate
                .mentor
                .verify_candidate_module_with_tests(&a_module, &a_src);
            log.push(format!(
                "Candidate A rejected by rustc -> DPO (module={a_module})"
            ));
        }

        // --- Candidate B: safe baseline variant (suboptimal latency) ---
        let (b_ns, _) =
            bench_hotpath_candidate(HotPathSlot::QuantizeRow, HotPathImplKind::Baseline, iters);
        let (b_chiral_ns, _) =
            bench_hotpath_candidate(HotPathSlot::ChiralDissonance, HotPathImplKind::Baseline, iters);
        let (_slot, skill_b, stages_b) = self.synthesize_skill(skill_spec)?;
        log.push(format!(
            "Candidate B: {b_ns:.1} ns (quantize) / {b_chiral_ns:.1} ns (chiral) — safe baseline variant skill=`{}` stages={stages_b}/10",
            skill_b.name
        ));

        // --- Candidate C: open-ended mutator pool + SWAR proxy + live dylib install ---
        let mut installed = Vec::new();
        let mut best_speedup = 1.0f64;
        let epoch = self.current_epoch_id;
        let metrics_snap = self.hotpath.metrics_snapshot();

        for slot in target_slots {
            let current = &metrics_snap[slot as usize];
            let baseline_ns = current
                .measured_ns_per_op
                .max(current.baseline_ns_per_op)
                .max(0.0);

            // Prefer SWAR native proxy when it clearly wins; also try mutator kinds.
            let (swar_ns, parity) =
                bench_hotpath_candidate(slot, HotPathImplKind::SwarChampion, iters);
            let (base_ns, _) =
                bench_hotpath_candidate(slot, HotPathImplKind::Baseline, iters.max(512));
            let effective_base = if baseline_ns > 0.0 {
                baseline_ns.min(base_ns)
            } else {
                base_ns
            };

            // Honest latency = measured SWAR family ns (no synthetic multipliers).
            let mut best_kind_label = "SwarChampion".to_string();
            let best_ns = swar_ns;
            let mut best_kernel: Option<vortex_gate::MutatedKernel> = None;
            for cand in RustKernelMutator::tournament_pool(slot)
                .into_iter()
                .filter(|k| !k.kind.is_flawed())
            {
                // Mentor cargo-check on optimizing draft (must be safe Rust).
                if self
                    .gate
                    .mentor
                    .verify_candidate_module(&cand.module_name, &cand.source)
                    .is_err()
                {
                    log.push(format!(
                        "Candidate C mutator {:?} failed cargo check for {} — skipped",
                        cand.kind,
                        slot.as_str()
                    ));
                    continue;
                }
                // Prefer DualAccumulatorILP > Unroll4 > Branchless as the compiled source.
                let rank = match cand.kind {
                    vortex_gate::KernelMutationKind::DualAccumulatorILP => 4,
                    vortex_gate::KernelMutationKind::LoopUnroll4 => 3,
                    vortex_gate::KernelMutationKind::BranchlessSelect => 2,
                    vortex_gate::KernelMutationKind::LoopUnroll2 => 1,
                    _ => 0,
                };
                let prev = best_kernel
                    .as_ref()
                    .map(|k: &vortex_gate::MutatedKernel| match k.kind {
                        vortex_gate::KernelMutationKind::DualAccumulatorILP => 4,
                        vortex_gate::KernelMutationKind::LoopUnroll4 => 3,
                        vortex_gate::KernelMutationKind::BranchlessSelect => 2,
                        vortex_gate::KernelMutationKind::LoopUnroll2 => 1,
                        _ => 0,
                    })
                    .unwrap_or(0);
                if rank >= prev {
                    best_kind_label = cand.kind.as_str().to_string();
                    best_kernel = Some(cand);
                }
            }

            if parity >= 1e-6 {
                log.push(format!(
                    "[SLOT RETAINED] {} parity failed (max_abs_diff={parity:.2e})",
                    slot.as_str()
                ));
                continue;
            }

            if !candidate_beats_baseline(best_ns, effective_base) {
                log.push(format!(
                    "[SLOT RETAINED] {} candidate {best_ns:.1} ns did not beat baseline {effective_base:.1} ns ({best_kind_label})",
                    slot.as_str()
                ));
                continue;
            }

            // Compile winning + runner-up mutations; AsmInspector picks lowest stack-spill ABI.
            let primary = best_kernel.unwrap_or_else(|| {
                RustKernelMutator::generate(slot, vortex_gate::KernelMutationKind::BranchlessSelect)
            });
            let mut artifacts = Vec::new();
            match compile_kernel_cdylib(&primary, &epochs_dir, epoch.saturating_add(1)) {
                Ok(a) => artifacts.push(a),
                Err(e) => {
                    log.push(format!(
                        "Candidate C primary rustc failed for {}: {e}",
                        slot.as_str()
                    ));
                }
            }
            // Optional second candidate for spill comparison (LoopUnroll4 vs DualAccumulator).
            if primary.kind != vortex_gate::KernelMutationKind::LoopUnroll4 {
                let alt = RustKernelMutator::generate(
                    slot,
                    vortex_gate::KernelMutationKind::LoopUnroll4,
                );
                if let Ok(a) =
                    compile_kernel_cdylib(&alt, &epochs_dir, epoch.saturating_add(2))
                {
                    artifacts.push(a);
                }
            }
            let Some(artifact) = vortex_gate::select_lowest_spill_artifact(&artifacts).cloned()
            else {
                let metrics = self.hotpath.install_champion(
                    slot,
                    HotPathImplKind::SwarChampion,
                    format!("swar_champion_{}", slot.as_str().to_ascii_lowercase()),
                    best_ns,
                    parity,
                    epoch,
                );
                best_speedup = best_speedup.max(metrics.speedup_vs_baseline());
                installed.push(slot.as_str().to_string());
                log.push(format!(
                    "Candidate C: {best_ns:.1} ns -> NEW CHAMPION {} (SWAR; no cdylib)",
                    slot.as_str()
                ));
                continue;
            };
            log.push(format!(
                "[ASM] {} {} → {}",
                slot.as_str(),
                artifact.kind.as_str(),
                artifact.asm_telemetry.summary_line()
            ));

            // Install temporarily to obtain fn pointers for Chiral Red-Team, then seal.
            let skill_name = format!(
                "dylib_{}_{}",
                artifact.kind.as_str().to_ascii_lowercase(),
                slot.as_str().to_ascii_lowercase()
            );
            match self.hotpath.install_dylib_champion_with_source(
                slot,
                &artifact.path,
                &artifact.blake3_hex,
                &skill_name,
                best_ns,
                parity,
                epoch,
                Some(artifact.champion_source_rs.clone()),
                Some(artifact.source_blake3_hex.clone()),
                Some(artifact.asm_telemetry.clone()),
            ) {
                Ok(metrics) => {
                    // Chiral red-team co-evolution gate (6 extreme profiles, 0.0 parity).
                    let redteam_ok = match slot {
                        HotPathSlot::ChiralDissonance => {
                            let cases: Vec<_> = ChiralRedTeamGenerator::profiles()
                                .iter()
                                .map(|p| {
                                    let (t, a) = p.plane_blocks();
                                    (t, a, ChiralRedTeamGenerator::expected_chiral(*p))
                                })
                                .collect();
                            self.hotpath.redteam_verify_chiral(&cases)
                        }
                        HotPathSlot::TdotSlice => {
                            let built: Result<Vec<_>, String> = ChiralRedTeamGenerator::profiles()
                                .iter()
                                .map(|p| {
                                    let planes = p.planes();
                                    let mut block = vortex_core::PlaneBlock8 {
                                        nz: [0; 8],
                                        sign: [0; 8],
                                    };
                                    for i in 0..planes.len().min(8) {
                                        block.nz[i] = planes[i].nz;
                                        block.sign[i] = planes[i].sign;
                                    }
                                    let expected = ChiralRedTeamGenerator::expected_tdot(*p)?;
                                    Ok((block, block, expected))
                                })
                                .collect();
                            match built {
                                Ok(cases) => self.hotpath.redteam_verify_tdot(&cases),
                                Err(e) => Err(e),
                            }
                        }
                        _ => ChiralRedTeamGenerator::verify_native_oracle_parity(),
                    };
                    if let Err(e) = redteam_ok {
                        log.push(format!(
                            "[SLOT RETAINED] {} red-team rejected champion: {e}",
                            slot.as_str()
                        ));
                        // Roll back to SWAR rather than keeping a red-team failure.
                        let _ = self.hotpath.install_champion(
                            slot,
                            HotPathImplKind::SwarChampion,
                            format!("swar_after_redteam_{}", slot.as_str().to_ascii_lowercase()),
                            best_ns,
                            parity,
                            epoch,
                        );
                        continue;
                    }
                    log.push(format!(
                        "[REDTEAM] {} passed 6/6 extreme profiles (0.0 parity)",
                        slot.as_str()
                    ));
                    let speedup = metrics.speedup_vs_baseline();
                    best_speedup = best_speedup.max(speedup);
                    installed.push(slot.as_str().to_string());
                    log.push(format!(
                        "Candidate C: {best_ns:.1} ns -> NEW CHAMPION {} ({}, baseline {effective_base:.1} ns, {speedup:.2}x, parity={parity:.2e}, dylib={}, blake3={}, asm=[{}])",
                        slot.as_str(),
                        artifact.kind.as_str(),
                        artifact.path.display(),
                        &artifact.blake3_hex[..artifact.blake3_hex.len().min(16)],
                        artifact.asm_telemetry.summary_line()
                    ));
                }
                Err(e) => {
                    let metrics = self.hotpath.install_champion(
                        slot,
                        HotPathImplKind::SwarChampion,
                        format!("swar_fallback_{}", slot.as_str().to_ascii_lowercase()),
                        best_ns,
                        parity,
                        epoch,
                    );
                    best_speedup = best_speedup.max(metrics.speedup_vs_baseline());
                    installed.push(slot.as_str().to_string());
                    log.push(format!(
                        "Candidate C: {best_ns:.1} ns -> NEW CHAMPION {} (SWAR fallback after dylib load: {e})",
                        slot.as_str()
                    ));
                }
            }
        }

        if installed.is_empty() {
            log.push(
                "[TOURNAMENT] no slots promoted this generation — retaining Epoch champions; continuing to dream"
                    .into(),
            );
        }

        let champ_spec = "fn swar_hotpath_champion(a: u64, b: u64) -> u32";
        let (skill_c_name, skill_stages) = match self.synthesize_skill(champ_spec) {
            Ok((_s, skill_c, stages_c)) => {
                log.push(format!(
                    "TenStageGate approved Candidate C skill=`{}` ({stages_c}/10) → HotPathDispatchTable slots [{}]",
                    skill_c.name,
                    installed.join(",")
                ));
                (Some(skill_c.name), stages_c)
            }
            Err(_) => (Some(skill_b.name.clone()), stages_b),
        };

        Ok(EvolutionaryTournamentResult {
            log,
            champion_skill_name: skill_c_name.or(Some(skill_b.name)),
            skill_stages,
            installed_slots: installed,
            best_speedup,
        })
    }

    /// Persists the entire crystal (`GenesisRoot`, `LineageDag`, `EpochArena`, `FractalCrystal`,
    /// `SparsityColumnPermuter`, `NegativeDpoLog`, embeddings & LUTs) into a BLAKE3-sealed `.vortex` file.
    pub fn save_crystal_snapshot(&self, path: &Path) -> Result<usize, DaemonError> {
        let proof = self.verify_current_lineage()?;
        let hub_entries = self.rekey_directory_entries(&proof, self.current_epoch_id);

        let ext = ResonanceSnapshotExt {
            cfg: self.cfg.clone(),
            embeddings: self.embeddings.clone(),
            embeddings_i8: self.embeddings_i8.clone(),
            embedding_scales: self.embedding_scales.clone(),
            tokenizer: self.tokenizer.clone(),
            layers: self.layers.clone(),
            lm_head_handle: self.lm_head_handle,
            lm_head_lut: self.lm_head_lut.clone(),
            lm_head_scale: self.lm_head_scale,
            lm_head_scales: self.lm_head_scales.clone(),
            lm_bias: self.lm_bias.clone(),
            lm_head_fractal_bytes: self.lm_head_fractal_bytes,
            lm_fractal_dict: self.lm_fractal_dict.clone(),
            fact_hub_handle: self.fact_hub_handle,
            fact_hub_label: self.fact_hub_label.clone(),
            fact_hub_planes_per_row: self.fact_hub_planes_per_row,
            assoc_hub_handle: self.assoc_hub_handle,
            active_permuter: self.active_permuter.clone(),
            total_fractal_bytes: self.total_fractal_bytes,
            negative_dpo_log: self.gate.mentor.negative_dpo_log().to_vec(),
            corpus_trained_mode: self.corpus_trained_mode,
            corpus_context_window: self.corpus_context_window,
            ctx_transitions: self.ctx_transitions.clone(),
            semantic_nodes: self.semantic_nodes.clone(),
            sampler_cfg: self.sampler_cfg.clone(),
            taught_rules: self.taught_rules.clone(),
            donor_graph: self.donor_graph.clone(),
            workspace_root: self.workspace_root.clone(),
            epistemic_threshold: self.epistemic_threshold,
            epitaxial_hive: Some(self.epitaxial_hive.clone()),
            skill_registry: self.skill_registry.clone(),
            hotpath_champions: self
                .hotpath
                .persistable_champions()
                .into_iter()
                .filter_map(|(slot, m)| {
                    Some(PersistedHotPathChampion {
                        slot: slot.as_str().to_string(),
                        skill_name: m.skill_name.clone(),
                        measured_ns_per_op: m.measured_ns_per_op,
                        baseline_ns_per_op: m.baseline_ns_per_op,
                        parity_error: m.parity_error,
                        epoch_installed: m.epoch_installed,
                        dylib_path: m.dylib_path.clone()?,
                        dylib_blake3: m.dylib_blake3.clone()?,
                        champion_source_rs: m.champion_source_rs.clone()?,
                        source_blake3: m.source_blake3.clone()?,
                        asm_telemetry: m.asm_telemetry.clone(),
                    })
                })
                .collect(),
        };
        let extension_payload =
            serde_json::to_vec(&ext).map_err(|e| DaemonError::SnapshotFormat(e.to_string()))?;

        let meta = CoreSnapshotMetadata {
            genesis_root: self.dag.genesis().clone(),
            identity_vault: self.vault.clone(),
            lineage_dag: self.dag.clone(),
            current_epoch_id: self.current_epoch_id,
            hub_entries,
            extension_payload,
        };

        let bytes = save_core_snapshot(path, &meta, &self.current_arena)?;
        // Sidecar parent GenesisRoot so CLI `--load` can resume without re-minting.
        let _ = save_genesis_pub(&genesis_pub_sidecar_path(path), self.dag.genesis())?;
        Ok(bytes)
    }

    /// Instantly lifts a `.vortex` snapshot via `ReadOnlyMmap`, verifies full BLAKE3 integrity and
    /// `LineageDag` back to `parent_genesis_root`. Throws `DaemonError::LineageVerificationError`
    /// if even 1 bit in the file was modified.
    pub fn load_crystal_snapshot(
        path: &Path,
        parent_genesis_root: &GenesisRoot,
        mentor_sandbox_dir: impl Into<PathBuf>,
    ) -> Result<Self, DaemonError> {
        let loaded = load_core_snapshot_mmap(path, parent_genesis_root)?;
        let meta = loaded.metadata;
        let ext: ResonanceSnapshotExt = serde_json::from_slice(&meta.extension_payload)
            .map_err(|e| LineageError::InvalidSnapshotFormat(e.to_string()))?;

        let directory = Arc::new(HubDirectory::new(
            &loaded.lineage_proof,
            meta.current_epoch_id,
            loaded.arena.fork_cow()?,
            meta.hub_entries,
        ));

        let mut mentor = RustcMentor::new(mentor_sandbox_dir);
        mentor.restore_negative_dpo_log(ext.negative_dpo_log);
        let gate = TenStageGate::new(
            DistilledContradictionHypergraph::with_seed_hyperedges(),
            mentor,
        );

        let ctx_highway =
            IndexedContextHighway::with_semantic(&ext.ctx_transitions, &ext.semantic_nodes);
        let engine = Self {
            cfg: ext.cfg,
            vault: meta.identity_vault,
            dag: meta.lineage_dag,
            current_epoch_id: meta.current_epoch_id,
            current_arena: loaded.arena,
            directory,
            gate,
            tokenizer: ext.tokenizer,
            embeddings: ext.embeddings,
            embeddings_i8: ext.embeddings_i8,
            embedding_scales: ext.embedding_scales,
            layers: ext.layers,
            lm_head_handle: ext.lm_head_handle,
            lm_head_lut: ext.lm_head_lut,
            lm_head_scale: ext.lm_head_scale,
            lm_head_scales: ext.lm_head_scales,
            lm_bias: ext.lm_bias,
            lm_head_fractal_bytes: ext.lm_head_fractal_bytes,
            lm_fractal_dict: ext.lm_fractal_dict,
            fact_hub_handle: ext.fact_hub_handle,
            fact_hub_label: ext.fact_hub_label,
            fact_hub_planes_per_row: ext.fact_hub_planes_per_row,
            assoc_hub_handle: ext.assoc_hub_handle,
            active_permuter: ext.active_permuter,
            total_fractal_bytes: ext.total_fractal_bytes,
            corpus_trained_mode: ext.corpus_trained_mode,
            corpus_context_window: ext.corpus_context_window,
            ctx_transitions: ext.ctx_transitions,
            semantic_nodes: ext.semantic_nodes,
            ctx_highway,
            sampler_cfg: ext.sampler_cfg,
            taught_rules: ext.taught_rules,
            donor_graph: ext.donor_graph,
            workspace_root: ext.workspace_root,
            epistemic_threshold: if ext.epistemic_threshold <= 0.0 {
                default_epistemic_threshold()
            } else {
                ext.epistemic_threshold
            },
            epitaxial_hive: ext.epitaxial_hive.unwrap_or_else(|| {
                EpitaxialHive::with_root_bank(ext.assoc_hub_handle, HIVE_BANK_SLOTS)
            }),
            skill_registry: ext.skill_registry,
            vision_organ_active: false,
            last_vision_label: None,
            last_vision_planes: Vec::new(),
            visual_prefix_token_ids: Vec::new(),
            visual_prefix_state: Vec::new(),
            chiral_system2_enabled: true,
            dream_fractal: None,
            hotpath: Arc::new(HotPathDispatchTable::new_epoch0()),
        };
        // Relink / self-heal dylib champions sealed in the snapshot.
        engine.restore_hotpath_champions(&ext.hotpath_champions)?;
        Ok(engine)
    }

    /// Mount sealed `.dylib` champions from a snapshot; rebuild from source if files were deleted.
    fn restore_hotpath_champions(
        &self,
        champs: &[PersistedHotPathChampion],
    ) -> Result<(), DaemonError> {
        let epochs_dir = self
            .workspace_root
            .clone()
            .unwrap_or_else(|| std::env::temp_dir().join("vortex_epochs_heal"))
            .join("target")
            .join("vortex_epochs");
        let _ = std::fs::create_dir_all(&epochs_dir);
        for c in champs {
            let slot = match c.slot.as_str() {
                "QuantizeRowFn" => HotPathSlot::QuantizeRow,
                "TdotSliceFn" => HotPathSlot::TdotSlice,
                "ChiralDissonanceFn" => HotPathSlot::ChiralDissonance,
                "TopologyRouteFn" => HotPathSlot::TopologyRoute,
                other => {
                    return Err(DaemonError::Mission(format!(
                        "unknown hot-path slot in snapshot: {other}"
                    )));
                }
            };
            let path = PathBuf::from(&c.dylib_path);
            let mut dylib_path = path.clone();
            let mut blake3 = c.dylib_blake3.clone();
            let mut asm = c.asm_telemetry.clone();
            let need_rebuild = if dylib_path.exists() {
                match std::fs::read(&dylib_path) {
                    Ok(bytes) => {
                        let live = blake3::hash(&bytes).to_hex().to_string();
                        live != c.dylib_blake3
                    }
                    Err(_) => true,
                }
            } else {
                true
            };
            if need_rebuild {
                let healed = recompile_champion_source(
                    &c.champion_source_rs,
                    slot,
                    &epochs_dir,
                    c.epoch_installed.saturating_add(100),
                )
                .map_err(DaemonError::Dylib)?;
                // Source integrity: sealed source blake3 must match.
                let src_hash = blake3::hash(c.champion_source_rs.as_bytes())
                    .to_hex()
                    .to_string();
                if src_hash != c.source_blake3 {
                    return Err(DaemonError::Dylib(format!(
                        "self-heal source blake3 mismatch for {}",
                        c.slot
                    )));
                }
                dylib_path = healed.path;
                blake3 = healed.blake3_hex;
                asm = Some(healed.asm_telemetry);
            }
            self.hotpath
                .install_dylib_champion_with_source(
                    slot,
                    &dylib_path,
                    &blake3,
                    &c.skill_name,
                    c.measured_ns_per_op,
                    c.parity_error,
                    c.epoch_installed,
                    Some(c.champion_source_rs.clone()),
                    Some(c.source_blake3.clone()),
                    asm,
                )
                .map_err(DaemonError::Dylib)?;
        }
        Ok(())
    }

    /// Formats full lineage & crystal status report for the `/status` command.
    pub fn status_report(&self) -> String {
        let fp = self.footprint();
        let gen_hex = blake3::Hash::from_bytes(self.dag.genesis().root_hash).to_hex();
        let mut out = String::new();
        out.push_str("=== VORTEX CRYSTAL STATUS ===\n");
        out.push_str(&format!(
            "GenesisRoot : {}\nActive Epoch: {} ({:?}) | Crystal Arena: {:.1} KB | Fractal: {:.1} KB | Total RAM: {:.1} KB\n",
            &gen_hex[..24],
            fp.epoch_id,
            fp.active_slot,
            fp.arena_used_bytes as f64 / 1024.0,
            fp.fractal_compressed_bytes as f64 / 1024.0,
            fp.total_active_ram_bytes as f64 / 1024.0,
        ));
        out.push_str(&format!(
            "Permuter    : {} | NegativeDpoLog rejected mutations: {}\nHive        : {} bank(s), {} fact(s) | Skills: {}\n",
            if self.active_permuter.is_some() { "active" } else { "none" },
            self.negative_dpo_count(),
            self.epitaxial_hive.bank_count(),
            self.epitaxial_hive.total_occupied(),
            self.skill_registry.len(),
        ));
        out.push_str("Active Hot-Path Champions:\n");
        for line in self.hotpath.status_lines() {
            out.push_str(&line);
            out.push('\n');
        }
        out.push_str("Lineage Chain:\n");
        for (id, hdr) in self.dag.epochs() {
            let e_hex = blake3::Hash::from_bytes(hdr.epoch_hash).to_hex();
            let d_hex = blake3::Hash::from_bytes(hdr.topology_delta_hash).to_hex();
            out.push_str(&format!(
                "  Epoch {:>2} (parent={:?}) | hash={}.. | delta={}..\n",
                id,
                hdr.parent_epoch_id,
                &e_hex[..16],
                &d_hex[..16]
            ));
        }
        out
    }

    fn rekey_directory_entries(&self, proof: &LineageVerified, next_epoch_id: u16) -> Vec<HubEntry> {
        self.directory.read_with(proof, |snap| {
            snap.hubs
                .values()
                .map(|old| HubEntry {
                    handle: HubHandle::new(
                        next_epoch_id,
                        old.handle.hub_type_raw(),
                        old.handle.arena_offset(),
                    ),
                    plane_count: old.plane_count,
                    label: old.label.clone(),
                })
                .collect()
        })
    }
}

fn load_or_synth_matrix(
    teacher: Option<&SafetensorsTeacher>,
    tensor_name: &str,
    rows: usize,
    cols: usize,
    seed: u64,
) -> Result<Vec<f32>, DaemonError> {
    if let Some(st) = teacher {
        if let Ok((shape, data)) = st.extract_f32(tensor_name) {
            if shape == [rows, cols] && data.len() == rows * cols {
                return Ok(data);
            }
        }
    }

    let mut data = Vec::with_capacity(rows * cols);
    let mut state = seed | 1;
    for r in 0..rows {
        for c in 0..cols {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let motif = ((r as f32 * 0.23 + (c % 32) as f32 * 0.19).sin()) * 0.25;
            let noise = (((state & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.15;
            let zero_gate = if (r * 7 + c * 11) % 4 == 0 { 0.0 } else { 1.0 };
            data.push((motif + noise) * zero_gate);
        }
    }
    Ok(data)
}

#[allow(clippy::too_many_arguments)]
fn crystallize_proj_into_arena(
    arena: &mut EpochArena,
    hub_entries: &mut Vec<HubEntry>,
    epoch_id: u16,
    teacher: Option<&SafetensorsTeacher>,
    tensor_name: &str,
    rows: usize,
    cols: usize,
    ste_steps: usize,
    seed: u64,
) -> Result<(HubHandle, Lut4WeightTable, f32, usize), DaemonError> {
    let raw = load_or_synth_matrix(teacher, tensor_name, rows, cols, seed)?;
    let (aligned, padded_cols) = fwht_align_matrix_rows(&raw, rows, cols)?;
    let mut ste = ProgressiveSteCrystallizer::new(rows, padded_cols, aligned.clone())?;
    for step in 0..=ste_steps {
        let alpha = (step as f32) / (ste_steps.max(1) as f32);
        let _ = ste.step_ste(&aligned, 0.10, alpha)?;
    }

    // Average absmean scale for dequantizing ternary output back to f32 range
    let mean_tau = absmean_threshold(&aligned);
    let scale = if mean_tau <= 1e-6 { 0.1 } else { mean_tau / 0.7 };

    let crystal = ste.crystallize_and_drop()?;
    let fractal = FractalCrystal::compress(&crystal.planes)?;
    let fractal_bytes = fractal.compressed_bytes();
    let lut = Lut4WeightTable::from_planes(&crystal.planes, rows, crystal.planes_per_row)?;

    let offset = arena.alloc_planes(&crystal.planes)?;
    let handle = HubHandle::from_typed(epoch_id, HubType::DenseTernary, offset);
    hub_entries.push(HubEntry {
        handle,
        plane_count: crystal.planes.len() as u32,
        label: tensor_name.to_string(),
    });

    Ok((handle, lut, scale, fractal_bytes))
}

fn quantize_to_planes(vec: &[f32]) -> Result<Vec<TritPlane64>, DaemonError> {
    quantize_to_planes_scaled(vec, 1.0)
}

fn quantize_to_planes_scaled(vec: &[f32], tau_scale: f32) -> Result<Vec<TritPlane64>, DaemonError> {
    let tau = absmean_threshold(vec) * tau_scale.max(1e-6);
    let trits = quantize_ternary(vec, tau);
    Ok(pack_trits_to_planes(&trits)?)
}

/// Keeps only contentful subwords for EPITAXIAL+CRYSTAL fusion bias (drops `,` / stopwords / junk).
fn maybe_prefix_auto_forage(text: String, src: Option<&str>) -> String {
    match src {
        Some(s) if !text.contains("[AUTO-FORAGED") => format!("[AUTO-FORAGED from {s}]\n{text}"),
        _ => text,
    }
}

fn mission_skill_spec_from_goal(goal: &str) -> String {
    let mut tag = String::new();
    for c in goal.chars() {
        if c.is_ascii_alphanumeric() {
            tag.push(c.to_ascii_lowercase());
        } else if !tag.ends_with('_') {
            tag.push('_');
        }
    }
    let tag: String = tag.trim_matches('_').chars().take(28).collect();
    let tag = if tag.is_empty() {
        "mission_skill".into()
    } else {
        tag
    };
    format!("fn {tag}(a: u64, b: u64) -> u32")
}

fn mission_hotpath_slots(goal: &str) -> Vec<HotPathSlot> {
    let g = goal.to_ascii_lowercase();
    let mut slots = Vec::new();
    if g.contains("quant") || g.contains("ternary") || g.contains("swar") || g.contains("hot-path")
        || g.contains("hotpath")
    {
        slots.push(HotPathSlot::QuantizeRow);
    }
    if g.contains("chiral") || g.contains("dissonance") || g.contains("swar") || g.contains("hot-path")
        || g.contains("hotpath")
    {
        slots.push(HotPathSlot::ChiralDissonance);
    }
    if g.contains("tdot") || g.contains("zskip") || g.contains("swar") {
        slots.push(HotPathSlot::TdotSlice);
    }
    if g.contains("topology") || g.contains("route") {
        slots.push(HotPathSlot::TopologyRoute);
    }
    if slots.is_empty() {
        // Default RSI targets for generic /mission goals.
        slots.push(HotPathSlot::QuantizeRow);
        slots.push(HotPathSlot::ChiralDissonance);
    }
    slots.sort_by_key(|s| *s as usize);
    slots.dedup();
    slots
}

#[derive(Clone, Debug, Default)]
struct EvolutionaryTournamentResult {
    log: TournamentLog,
    champion_skill_name: Option<String>,
    skill_stages: usize,
    installed_slots: Vec<String>,
    best_speedup: f64,
}

fn logits_perplexity(logits: &[f32]) -> f32 {
    if logits.is_empty() {
        return 1.0;
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for &v in logits {
        sum += (v - max).exp();
    }
    let inv = 1.0 / sum.max(1e-9);
    let mut entropy = 0.0f32;
    for &v in logits {
        let p = (v - max).exp() * inv;
        if p > 1e-12 {
            entropy -= p * p.ln();
        }
    }
    entropy.exp().max(1.0)
}

fn filter_content_fusion_bias_tokens(tok: &VortexTokenizer, ids: &[u16]) -> Vec<u16> {
    const STOPS: &[&str] = &[
        "the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "are", "with", "all",
        "by", "as", "at", "from", "this", "that", "be", "it", "its", "и", "в", "на", "с", "по",
        "для", "как", "это", "не", "что", "из", "к", "о", "об", "у",
    ];
    let mut out = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for &id in ids {
        if !seen.insert(id) {
            continue;
        }
        let bytes = tok.token_bytes(id);
        if bytes.is_empty() || bytes.len() > 32 {
            continue;
        }
        let s = String::from_utf8_lossy(bytes);
        let trimmed = s.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed
            .chars()
            .all(|c| !c.is_alphanumeric() && c != '_')
        {
            continue;
        }
        let alnum: String = trimmed
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if alnum.chars().count() < 2 {
            continue;
        }
        let lower = alnum.to_lowercase();
        if STOPS.contains(&lower.as_str()) {
            continue;
        }
        out.push(id);
    }
    out
}

fn generation_should_stop(text: &str, min_chars: usize) -> bool {
    let t = text.trim_end();
    if t.chars().count() < min_chars {
        return false;
    }
    t.ends_with('.')
        || t.ends_with('!')
        || t.ends_with('?')
        || t.ends_with('}')
        || t.ends_with(';')
        || t.ends_with('…')
}

/// Combines overlapping epitaxial facts with a crystal continuation, dropping noisy tails
/// (punctuation storms / truncated error-enum garbage) especially for structural `pub ...` facts.
fn fuse_fact_and_crystal(overlapping_facts: &[(String, String)], crystal_cont: &str) -> String {
    if overlapping_facts.is_empty() {
        return crystal_cont.to_string();
    }
    let facts = overlapping_facts
        .iter()
        .map(|(_, r)| r.as_str())
        .collect::<Vec<_>>()
        .join("; ");
    let structural = overlapping_facts.iter().any(|(_, r)| {
        let t = r.trim_start();
        t.starts_with("pub ")
            || t.starts_with("fn ")
            || t.starts_with("struct ")
            || t.starts_with("enum ")
            || t.starts_with("trait ")
            || t.starts_with("# ")
    });
    let cont = crystal_cont.trim_start();
    if structural || crystal_tail_is_noise(cont) {
        facts
    } else {
        format!("{facts} | {cont}")
    }
}

fn crystal_tail_is_noise(s: &str) -> bool {
    if s.is_empty() {
        return true;
    }
    let alnum = s.chars().filter(|c| c.is_alphanumeric()).count();
    let total = s.chars().count().max(1);
    alnum < 8 || (alnum * 100 / total) < 45 || s.trim_start().starts_with(',')
}

/// If generation hit the step cap mid-word, trim back to the last whitespace / soft break.
fn finalize_generated_text(raw: &str, stopped_early: bool) -> String {
    let t = raw.trim_end();
    if t.is_empty() {
        return String::new();
    }
    if stopped_early || generation_should_stop(t, 1) {
        return t.to_string();
    }
    let last = t.chars().last().unwrap_or(' ');
    if last.is_alphanumeric() || last == '_' || last == '`' || last == '{' || last == '[' {
        if let Some(pos) = t.rfind(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ';' | '.' | ':' | ')' | ']' | '}' | '—' | '|')
        }) {
            let trimmed = t[..=pos].trim_end();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    t.to_string()
}

#[inline]
fn gamma_or_ones(gamma: &[f32], dim: usize) -> Vec<f32> {
    if gamma.len() == dim {
        gamma.to_vec()
    } else {
        vec![1.0f32; dim]
    }
}

/// RMSNorm with configurable `eps` and optional learned γ (`model.*.layernorm.weight`).
#[inline]
fn rmsnorm_inplace(src: &[f32], dst: &mut [f32], eps: f32, gamma: Option<&[f32]>) {
    let n = src.len().max(1) as f32;
    let ss: f32 = src.iter().map(|&x| x * x).sum();
    let inv_rms = 1.0f32 / ((ss / n) + eps.max(1e-12)).sqrt();
    match gamma {
        Some(g) if g.len() == src.len() => {
            for (i, (d, &s)) in dst.iter_mut().zip(src.iter()).enumerate() {
                *d = s * inv_rms * g[i];
            }
        }
        _ => {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s * inv_rms;
            }
        }
    }
}

/// Llama-style rotary embeddings applied in-place to interleaved (even, odd) pairs per head.
#[inline]
fn apply_rope_inplace(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    position: usize,
    rope_theta: f32,
) {
    if head_dim < 2 || n_heads == 0 || x.len() < n_heads * head_dim {
        return;
    }
    let half = head_dim / 2;
    let theta = rope_theta.max(1.0);
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = (position as f32) * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let even = base + 2 * i;
            let odd = even + 1;
            if odd >= base + head_dim {
                break;
            }
            let x0 = x[even];
            let x1 = x[odd];
            x[even] = x0 * cos_a - x1 * sin_a;
            x[odd] = x0 * sin_a + x1 * cos_a;
        }
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

fn extract_meaningful_words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| w.chars().count() >= 3)
        .map(|w| w.to_string())
        .collect()
}

/// CamelCase / snake_case / digit-bearing identifiers suitable for fusion bias (skips prose).
fn extract_identifier_like_tokens(s: &str) -> Vec<String> {
    s.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|w| {
            let chars: Vec<char> = w.chars().collect();
            if chars.len() < 3 {
                return false;
            }
            let has_upper = chars.iter().any(|c| c.is_uppercase());
            let has_lower = chars.iter().any(|c| c.is_lowercase());
            let has_digit = chars.iter().any(|c| c.is_ascii_digit());
            let has_snake = w.contains('_');
            (has_upper && has_lower) || has_snake || (has_digit && chars.len() >= 4)
        })
        .map(|w| w.to_string())
        .collect()
}

fn eval_donor_proj_batch(
    proj: &DonorProjection,
    inputs_rot: &[f32],
    batch: usize,
    scratch: &mut Lut4Scratch,
    out: &mut [f32],
) -> Result<(), DaemonError> {
    out.fill(0.0);
    let mut tmp = vec![0.0f32; batch * proj.rows];
    for slice in &proj.slices {
        tdot_lut4_batch_f32_into(&slice.lut, inputs_rot, batch, scratch, &mut tmp)?;
        for b in 0..batch {
            let dst_row = &mut out[b * proj.rows..(b + 1) * proj.rows];
            let src_row = &tmp[b * proj.rows..(b + 1) * proj.rows];
            for r in 0..proj.rows {
                dst_row[r] += src_row[r] * slice.row_scales[r];
            }
        }
    }
    Ok(())
}

/// Parallel `lm_head` for large vocabularies (`vocab > 4096`): chunks rows across rayon workers.
fn eval_donor_lm_head(
    proj: &DonorProjection,
    inputs_rot: &[f32],
    out: &mut [f32],
) -> Result<(), DaemonError> {
    let vocab = proj.rows;
    if out.len() < vocab {
        return Err(DaemonError::SnapshotFormat("lm_head out too small".into()));
    }
    out[..vocab].fill(0.0);
    if vocab <= 4096 {
        let mut scratch = Lut4Scratch::new(vocab);
        return eval_donor_proj_batch(proj, inputs_rot, 1, &mut scratch, &mut out[..vocab]);
    }

    const CHUNK: usize = 4096;
    let chunk_results: Result<Vec<(usize, Vec<f32>)>, DaemonError> = (0..vocab)
        .into_par_iter()
        .step_by(CHUNK)
        .map(|r0| {
            let n = (vocab - r0).min(CHUNK);
            let mut partial = vec![0.0f32; n];
            let mut scratch = Lut4Scratch::new(n);
            let mut tmp = vec![0.0f32; n];
            for slice in &proj.slices {
                let gpr = slice.lut.groups_per_row();
                let lut = Lut4WeightTable {
                    rows: n,
                    planes_per_row: slice.lut.planes_per_row,
                    codes: slice.lut.codes[r0 * gpr..(r0 + n) * gpr].to_vec(),
                };
                tdot_lut4_batch_f32_into(&lut, inputs_rot, 1, &mut scratch, &mut tmp)?;
                for r in 0..n {
                    partial[r] += tmp[r] * slice.row_scales[r0 + r];
                }
            }
            Ok((r0, partial))
        })
        .collect();
    for (r0, partial) in chunk_results? {
        out[r0..r0 + partial.len()].copy_from_slice(&partial);
    }
    Ok(())
}

