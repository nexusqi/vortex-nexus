use std::collections::HashMap;
use std::path::Path;

use safetensors::tensor::{Dtype, TensorView};
use serde::{Deserialize, Serialize};
use vortex_core::{tdot_zskip_slice, EpochArena, HubHandle, HubType, TritPlane64};
use vortex_surgeon::{CrystallizedHub, EpitaxialAppend};

use crate::crystallizer::{
    absmean_threshold, pack_trits_to_planes, quantize_ternary, ProgressiveSteCrystallizer,
};
use crate::error::FoundryError;
use crate::fractal::FractalCrystal;
use crate::fwht::{fwht_align_matrix_rows_block64, pad_to_block64};
use crate::teacher::{f32_to_bf16, SafetensorsTeacher};

pub const STREAMING_MAX_PEAK_RAM_BYTES: usize = 64 * 1024 * 1024;

const LAYER_PROJECTIONS: [&str; 7] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_out",
    "mlp_gate",
    "mlp_up",
    "mlp_down",
];

/// Configuration for generating a synthetic 6-layer transformer checkpoint when no external
/// `.safetensors` file is provided.
#[derive(Clone, Debug)]
pub struct SyntheticCheckpointConfig {
    pub d_model: usize,
    pub num_layers: usize,
    pub use_bf16: bool,
}

impl Default for SyntheticCheckpointConfig {
    fn default() -> Self {
        Self {
            d_model: 384,
            num_layers: 6,
            use_bf16: true,
        }
    }
}

/// Telemetry collected for a single streamed tensor.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerCrystallizationTelemetry {
    pub tensor_name: String,
    pub rows: usize,
    pub cols: usize,
    pub source_dtype: String,
    pub source_bytes: usize,
    pub trit_plane_bytes: usize,
    pub fractal_bytes: usize,
    pub no_jev_cosine_sim: f32,
    pub jev_cosine_sim: f32,
    pub no_jev_rel_error: f32,
    pub jev_rel_error: f32,
    pub zero_skipped_pct: f32,
    pub lane_zero_skipped_pct: f32,
    pub peak_working_ram_bytes: usize,
    pub arena_offset: u32,
    #[serde(skip)]
    pub row_scales: Vec<f32>,
}

/// Training-time anomaly that should trigger autonomous `/synthesize` of a layer calibrator.
#[derive(Clone, Debug)]
pub struct TrainingBottleneck {
    pub tensor_name: String,
    pub zero_skipped_pct: f32,
    pub relative_l2: f32,
    pub reason: String,
}

impl TrainingBottleneck {
    /// `block_zskip < 25%` or quantization `relative_l2 > 0.35`.
    pub fn detect(tel: &LayerCrystallizationTelemetry) -> Option<Self> {
        if tel.zero_skipped_pct < 25.0 {
            return Some(Self {
                tensor_name: tel.tensor_name.clone(),
                zero_skipped_pct: tel.zero_skipped_pct,
                relative_l2: tel.jev_rel_error,
                reason: format!(
                    "block_zskip {:.1}% < 25% on {}",
                    tel.zero_skipped_pct, tel.tensor_name
                ),
            });
        }
        if tel.jev_rel_error > 0.35 {
            return Some(Self {
                tensor_name: tel.tensor_name.clone(),
                zero_skipped_pct: tel.zero_skipped_pct,
                relative_l2: tel.jev_rel_error,
                reason: format!(
                    "relative_l2 {:.3} > 0.35 on {}",
                    tel.jev_rel_error, tel.tensor_name
                ),
            });
        }
        None
    }
}

/// End-to-end streaming summary across all layers in a model checkpoint.
#[derive(Clone, Debug)]
pub struct StreamingReport {
    pub layers: Vec<LayerCrystallizationTelemetry>,
    pub total_source_bytes: usize,
    pub total_trit_plane_bytes: usize,
    pub total_fractal_bytes: usize,
    pub avg_no_jev_cosine_sim: f32,
    pub avg_jev_cosine_sim: f32,
    pub avg_no_jev_rel_error: f32,
    pub avg_jev_rel_error: f32,
    pub avg_zero_skipped_pct: f32,
    pub avg_lane_zero_skipped_pct: f32,
    pub max_peak_working_ram_bytes: usize,
    pub arena_used_bytes: usize,
    pub crystallized_hubs: Vec<HubHandle>,
    /// Layers that tripped the autonomous synthesize threshold during distillation.
    pub bottlenecks: Vec<TrainingBottleneck>,
}

impl StreamingReport {
    /// Formats an honest human-readable telemetry table summarizing compression, JEV vs No-JEV
    /// accuracy on `Y = X * W`, and `TDOT.ZSKIP` zero-skip savings.
    pub fn format_telemetry_table(&self) -> String {
        let mut out = String::new();
        out.push_str(
            "Tensor                     | Src(KB) | Trit(KB) | Frac(KB) | Cos(NoJEV->JEV)  | RelErr(NoJEV->JEV) | ZSkip(Blk/Lane) | PeakRAM(KB)\n",
        );
        out.push_str(
            "---------------------------+---------+----------+----------+------------------+--------------------+-----------------+------------\n",
        );
        for l in &self.layers {
            out.push_str(&format!(
                "{:<26} | {:>7.1} | {:>8.1} | {:>8.1} | {:>6.4} -> {:<6.4} | {:>7.4} -> {:<7.4} | {:>5.1}% / {:>5.1}% | {:>10.1}\n",
                l.tensor_name,
                l.source_bytes as f64 / 1024.0,
                l.trit_plane_bytes as f64 / 1024.0,
                l.fractal_bytes as f64 / 1024.0,
                l.no_jev_cosine_sim,
                l.jev_cosine_sim,
                l.no_jev_rel_error,
                l.jev_rel_error,
                l.zero_skipped_pct,
                l.lane_zero_skipped_pct,
                l.peak_working_ram_bytes as f64 / 1024.0,
            ));
        }
        out.push_str(
            "---------------------------+---------+----------+----------+------------------+--------------------+-----------------+------------\n",
        );
        out.push_str(&format!(
            "TOTAL ({:>2} tensors)          | {:>7.1} | {:>8.1} | {:>8.1} | {:>6.4} -> {:<6.4} | {:>7.4} -> {:<7.4} | {:>5.1}% / {:>5.1}% | max {:>6.1}\n",
            self.layers.len(),
            self.total_source_bytes as f64 / 1024.0,
            self.total_trit_plane_bytes as f64 / 1024.0,
            self.total_fractal_bytes as f64 / 1024.0,
            self.avg_no_jev_cosine_sim,
            self.avg_jev_cosine_sim,
            self.avg_no_jev_rel_error,
            self.avg_jev_rel_error,
            self.avg_zero_skipped_pct,
            self.avg_lane_zero_skipped_pct,
            self.max_peak_working_ram_bytes as f64 / 1024.0,
        ));
        out
    }
}

/// Generates a realistic multi-layer `d = 384` transformer checkpoint in `.safetensors` format
/// (`attn_q`, `attn_k`, `attn_v`, `attn_out`, `mlp_gate`, `mlp_up`, `mlp_down` across `num_layers`)
/// with systematic outlier channels and structured low-rank motifs.
pub fn generate_synthetic_safetensors_checkpoint(
    path: &Path,
    cfg: &SyntheticCheckpointConfig,
) -> Result<(), FoundryError> {
    let d = cfg.d_model;
    let total_elems = d * d;

    // Build deterministic bytes for every tensor first, keeping raw buffers compact in BF16/F32.
    let mut raw_buffers: Vec<(String, Vec<u8>)> =
        Vec::with_capacity(cfg.num_layers * LAYER_PROJECTIONS.len());

    for layer_idx in 0..cfg.num_layers {
        for (proj_idx, proj_name) in LAYER_PROJECTIONS.iter().enumerate() {
            let name = format!("layers.{layer_idx}.{proj_name}.weight");
            let mut bytes = Vec::with_capacity(total_elems * if cfg.use_bf16 { 2 } else { 4 });

            for r in 0..d {
                let head = (r / 32) % 2;
                let r_motif = r % 16;
                for c in 0..d {
                    // Structured GQA/head motifs + sparse heavy outlier channels
                    let base = ((r_motif as f32 * 0.29 + (c % 32) as f32 * 0.27
                        + (head as f32) * 0.35
                        + (layer_idx as f32) * 0.41
                        + (proj_idx as f32) * 0.63)
                        .sin())
                        * 0.18;
                    let sparse_gate = if ((r_motif * 7 + c * 13 + proj_idx) % 5) == 0 {
                        0.0
                    } else {
                        base
                    };
                    let outlier = if c == 11 || c == 137 || c == 299 {
                        let sign = if (r_motif + layer_idx + proj_idx + c) % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        sign * 5.25
                    } else {
                        0.0
                    };
                    let val = sparse_gate + outlier;

                    if cfg.use_bf16 {
                        bytes.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
                    } else {
                        bytes.extend_from_slice(&val.to_le_bytes());
                    }
                }
            }
            raw_buffers.push((name, bytes));
        }
    }

    let dtype = if cfg.use_bf16 { Dtype::BF16 } else { Dtype::F32 };
    let mut views: HashMap<String, TensorView<'_>> = HashMap::with_capacity(raw_buffers.len());
    for (name, buf) in &raw_buffers {
        let view = TensorView::new(dtype, vec![d, d], buf)
            .map_err(|e| FoundryError::Safetensors(e.to_string()))?;
        views.insert(name.clone(), view);
    }

    let serialized =
        safetensors::serialize(&views, &None).map_err(|e| FoundryError::Safetensors(e.to_string()))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, serialized)?;
    Ok(())
}

/// Zero-OOM layer-by-layer streaming crystallizer designed for 8 GB RAM machines.
///
/// Streams one tensor at a time through:
/// `Read Tensor Slice -> FWHT Rotation (JEV) -> ProgressiveSteCrystallizer -> FractalCrystal -> EpitaxialAppend -> Drop f32 buffers`.
pub struct StreamingModelCrystallizer {
    pub ste_steps: usize,
    pub ste_lr: f32,
    pub max_working_ram_bytes: usize,
    pub epoch_id: u16,
}

impl Default for StreamingModelCrystallizer {
    fn default() -> Self {
        Self {
            ste_steps: 3,
            ste_lr: 0.12,
            max_working_ram_bytes: STREAMING_MAX_PEAK_RAM_BYTES,
            epoch_id: 1,
        }
    }
}

impl StreamingModelCrystallizer {
    /// Opens an existing `.safetensors` checkpoint, or generates a synthetic 6-layer `d = 384`
    /// checkpoint at `safetensors_path` if `generate_if_missing` is true and the file does not exist.
    pub fn crystallize_checkpoint(
        &self,
        safetensors_path: &Path,
        generate_if_missing: bool,
        synth_cfg: &SyntheticCheckpointConfig,
    ) -> Result<(EpochArena, StreamingReport), FoundryError> {
        if generate_if_missing && !safetensors_path.exists() {
            generate_synthetic_safetensors_checkpoint(safetensors_path, synth_cfg)?;
        }

        let teacher = SafetensorsTeacher::open(safetensors_path)?;
        let mut tensor_names = teacher.tensor_names()?;
        tensor_names.sort();

        // Pre-compute conservative EpochArena capacity from metadata only (no f32 allocation).
        let mut total_planes_needed = 0usize;
        for name in &tensor_names {
            let (_dtype, shape, _bytes) = teacher.tensor_meta(name)?;
            if shape.len() == 2 {
                let rows = shape[0];
                let padded_cols = pad_to_block64(shape[1]);
                total_planes_needed += rows * (padded_cols / 64).max(1);
            }
        }

        let mut arena = EpochArena::new_anon(total_planes_needed.max(64))?;
        let mut report_layers = Vec::with_capacity(tensor_names.len());
        let mut hubs = Vec::with_capacity(tensor_names.len());
        let mut bottlenecks = Vec::new();

        let mut total_source_bytes = 0usize;
        let mut total_trit_plane_bytes = 0usize;
        let mut total_fractal_bytes = 0usize;
        let mut max_peak_working_ram_bytes = 0usize;

        for name in &tensor_names {
            let (dtype, shape, source_bytes) = teacher.tensor_meta(name)?;
            if shape.len() != 2 {
                continue;
            }
            let rows = shape[0];
            let cols = shape[1];
            let estimated_peak = estimate_full_tensor_peak_bytes(rows, cols);
            let (telemetry, hub_handle) = if estimated_peak > self.max_working_ram_bytes {
                eprintln!(
                    "[STREAM] chunked crystallize {name} ({rows}x{cols}, est peak {:.1} MB > {:.1} MB budget)",
                    estimated_peak as f64 / (1024.0 * 1024.0),
                    self.max_working_ram_bytes as f64 / (1024.0 * 1024.0)
                );
                self.crystallize_tensor_chunked(
                    &teacher,
                    name,
                    rows,
                    cols,
                    dtype,
                    source_bytes,
                    &mut arena,
                )?
            } else {
                self.crystallize_tensor_inplace(
                    &teacher,
                    name,
                    rows,
                    cols,
                    dtype,
                    source_bytes,
                    &mut arena,
                )?
            };

            total_source_bytes += telemetry.source_bytes;
            total_trit_plane_bytes += telemetry.trit_plane_bytes;
            total_fractal_bytes += telemetry.fractal_bytes;
            max_peak_working_ram_bytes =
                max_peak_working_ram_bytes.max(telemetry.peak_working_ram_bytes);

            if let Some(bn) = TrainingBottleneck::detect(&telemetry) {
                eprintln!(
                    "[AUTO-SYNTH TRIGGER] {} (zskip={:.1}% rel_l2={:.3})",
                    bn.reason, bn.zero_skipped_pct, bn.relative_l2
                );
                bottlenecks.push(bn);
            }

            report_layers.push(telemetry);
            hubs.push(hub_handle);
        }

        let n = report_layers.len().max(1) as f32;
        let avg_no_jev_cosine_sim =
            report_layers.iter().map(|l| l.no_jev_cosine_sim).sum::<f32>() / n;
        let avg_jev_cosine_sim = report_layers.iter().map(|l| l.jev_cosine_sim).sum::<f32>() / n;
        let avg_no_jev_rel_error =
            report_layers.iter().map(|l| l.no_jev_rel_error).sum::<f32>() / n;
        let avg_jev_rel_error = report_layers.iter().map(|l| l.jev_rel_error).sum::<f32>() / n;
        let avg_zero_skipped_pct =
            report_layers.iter().map(|l| l.zero_skipped_pct).sum::<f32>() / n;
        let avg_lane_zero_skipped_pct =
            report_layers.iter().map(|l| l.lane_zero_skipped_pct).sum::<f32>() / n;

        let report = StreamingReport {
            layers: report_layers,
            total_source_bytes,
            total_trit_plane_bytes,
            total_fractal_bytes,
            avg_no_jev_cosine_sim,
            avg_jev_cosine_sim,
            avg_no_jev_rel_error,
            avg_jev_rel_error,
            avg_zero_skipped_pct,
            avg_lane_zero_skipped_pct,
            max_peak_working_ram_bytes,
            arena_used_bytes: arena.used_bytes(),
            crystallized_hubs: hubs,
            bottlenecks,
        };

        Ok((arena, report))
    }

    fn crystallize_tensor_inplace(
        &self,
        teacher: &SafetensorsTeacher,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: Dtype,
        source_bytes: usize,
        arena: &mut EpochArena,
    ) -> Result<(LayerCrystallizationTelemetry, HubHandle), FoundryError> {
        let (_shape, w_f32) = teacher.extract_f32(name)?;
        let padded_cols = pad_to_block64(cols);
        let batch = 8usize;
        let x_f32 = build_probe_batch(batch, cols);
        let y_ref = matmul_x_wt(&x_f32, batch, cols, &w_f32, rows);
        let w_no_jev = quantize_rows_with_scale(&w_f32, rows, cols);
        let y_no_jev = matmul_x_wt(&x_f32, batch, cols, &w_no_jev, rows);
        let (no_jev_cos, no_jev_err) = matmul_accuracy_metrics(&y_ref, &y_no_jev);
        let (x_rot, x_padded) = fwht_align_matrix_rows_block64(&x_f32, batch, cols)?;
        let (w_rot, w_padded) = fwht_align_matrix_rows_block64(&w_f32, rows, cols)?;
        debug_assert_eq!(x_padded, padded_cols);
        debug_assert_eq!(w_padded, padded_cols);
        let mean_abs_rot = (w_rot.iter().map(|x| x.abs()).sum::<f32>()
            / (w_rot.len().max(1) as f32))
            .max(1e-6);
        let w_rot_norm: Vec<f32> = w_rot.iter().map(|&x| x / mean_abs_rot).collect();
        let mut ste = ProgressiveSteCrystallizer::new(rows, padded_cols, w_rot_norm.clone())?;
        for step in 0..=self.ste_steps {
            let alpha = (step as f32) / (self.ste_steps.max(1) as f32);
            let _ = ste.step_ste(&w_rot_norm, self.ste_lr, alpha)?;
        }
        let row_scales: Vec<f32> = w_rot
            .chunks_exact(padded_cols)
            .map(optimal_ternary_row_scale)
            .collect();
        let peak_working_ram_bytes = (w_f32.len()
            + w_no_jev.len()
            + w_rot.len()
            + ste.latent_ram_bytes() / 4
            + x_rot.len()
            + y_ref.len() * 3)
            * std::mem::size_of::<f32>()
            + ste.latent_ram_bytes();
        if peak_working_ram_bytes > self.max_working_ram_bytes {
            return Err(FoundryError::DimensionMismatch {
                expected: self.max_working_ram_bytes,
                actual: peak_working_ram_bytes,
            });
        }
        let crystal = ste.crystallize_and_drop()?;
        let trit_plane_bytes = crystal.memory_bytes();
        let y_jev = eval_scaled_crystal_matmul(
            &crystal.planes,
            crystal.planes_per_row,
            rows,
            &row_scales,
            &x_rot,
            batch,
            padded_cols,
        );
        let (jev_cos, jev_err) = matmul_accuracy_metrics(&y_ref, &y_jev);
        let (zero_skipped_pct, lane_zero_skipped_pct) =
            measure_zskip(&crystal.planes, crystal.planes_per_row, &x_rot, padded_cols)?;
        let fractal = FractalCrystal::compress(&crystal.planes)?;
        let fractal_bytes = fractal.compressed_bytes();
        let (arena_offset, handle) =
            commit_crystal_planes(arena, self.epoch_id, name, crystal.planes)?;
        Ok((
            LayerCrystallizationTelemetry {
                tensor_name: name.to_string(),
                rows,
                cols,
                source_dtype: format!("{dtype:?}"),
                source_bytes,
                trit_plane_bytes,
                fractal_bytes,
                no_jev_cosine_sim: no_jev_cos,
                jev_cosine_sim: jev_cos,
                no_jev_rel_error: no_jev_err,
                jev_rel_error: jev_err,
                zero_skipped_pct,
                lane_zero_skipped_pct,
                peak_working_ram_bytes,
                arena_offset,
                row_scales,
            },
            handle,
        ))
    }

    /// Row-chunked crystallize for tensors whose full-f32 working set would exceed the 64 MB budget
    /// (e.g. SmolLM2 `embed_tokens` 49152×576).
    fn crystallize_tensor_chunked(
        &self,
        teacher: &SafetensorsTeacher,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: Dtype,
        source_bytes: usize,
        arena: &mut EpochArena,
    ) -> Result<(LayerCrystallizationTelemetry, HubHandle), FoundryError> {
        let padded_cols = pad_to_block64(cols);
        let planes_per_row = (padded_cols / 64).max(1);
        let batch = 4usize;
        let x_f32 = build_probe_batch(batch, cols);
        let (x_rot, _) = fwht_align_matrix_rows_block64(&x_f32, batch, cols)?;

        // ~8× f32 copies of a chunk must stay under budget (with headroom).
        let bytes_per_row = padded_cols
            .saturating_mul(std::mem::size_of::<f32>())
            .saturating_mul(10);
        let max_chunk_rows = (self.max_working_ram_bytes / 2 / bytes_per_row.max(1))
            .clamp(1, 2048)
            .min(rows);

        let mut all_planes = Vec::with_capacity(rows * planes_per_row);
        let mut row_scales = Vec::with_capacity(rows);
        let mut peak_working_ram_bytes = 0usize;
        let mut metric_no_jev_cos = 0.0f32;
        let mut metric_jev_cos = 0.0f32;
        let mut metric_no_jev_err = 0.0f32;
        let mut metric_jev_err = 0.0f32;
        let mut metric_taken = false;

        let mut row = 0usize;
        while row < rows {
            let n = (rows - row).min(max_chunk_rows);
            let (_full_rows, _full_cols, w_chunk) = teacher.extract_f32_rows(name, row, n)?;
            let chunk_peak = w_chunk.len()
                * std::mem::size_of::<f32>()
                * 8
                + x_rot.len() * std::mem::size_of::<f32>();
            if chunk_peak > self.max_working_ram_bytes {
                return Err(FoundryError::DimensionMismatch {
                    expected: self.max_working_ram_bytes,
                    actual: chunk_peak,
                });
            }
            peak_working_ram_bytes = peak_working_ram_bytes.max(chunk_peak);

            let (w_rot, _) = fwht_align_matrix_rows_block64(&w_chunk, n, cols)?;
            let mean_abs = (w_rot.iter().map(|x| x.abs()).sum::<f32>()
                / (w_rot.len().max(1) as f32))
                .max(1e-6);
            let w_rot_norm: Vec<f32> = w_rot.iter().map(|&x| x / mean_abs).collect();
            // Large vocab matrices: single-shot crystallize (skip multi-step STE) for throughput.
            let ste_steps = if rows > 8192 { 0 } else { self.ste_steps };
            let mut ste = ProgressiveSteCrystallizer::new(n, padded_cols, w_rot_norm.clone())?;
            for step in 0..=ste_steps {
                let alpha = if ste_steps == 0 {
                    1.0
                } else {
                    (step as f32) / (ste_steps.max(1) as f32)
                };
                let _ = ste.step_ste(&w_rot_norm, self.ste_lr, alpha)?;
            }
            let scales: Vec<f32> = w_rot
                .chunks_exact(padded_cols)
                .map(optimal_ternary_row_scale)
                .collect();
            let crystal = ste.crystallize_and_drop()?;
            debug_assert_eq!(crystal.planes_per_row, planes_per_row);
            all_planes.extend_from_slice(&crystal.planes);
            row_scales.extend_from_slice(&scales);

            if !metric_taken {
                let y_ref = matmul_x_wt(&x_f32, batch, cols, &w_chunk, n);
                let w_no_jev = quantize_rows_with_scale(&w_chunk, n, cols);
                let y_no_jev = matmul_x_wt(&x_f32, batch, cols, &w_no_jev, n);
                let (c0, e0) = matmul_accuracy_metrics(&y_ref, &y_no_jev);
                let y_jev = eval_scaled_crystal_matmul(
                    &crystal.planes,
                    planes_per_row,
                    n,
                    &scales,
                    &x_rot,
                    batch,
                    padded_cols,
                );
                let (c1, e1) = matmul_accuracy_metrics(&y_ref, &y_jev);
                metric_no_jev_cos = c0;
                metric_jev_cos = c1;
                metric_no_jev_err = e0;
                metric_jev_err = e1;
                metric_taken = true;
            }
            row += n;
        }

        let trit_plane_bytes = all_planes.len() * std::mem::size_of::<TritPlane64>();
        let (zero_skipped_pct, lane_zero_skipped_pct) = {
            // Probe zskip on a prefix of rows to avoid scanning 49k rows.
            let probe_rows = rows.min(256);
            let prefix = &all_planes[..probe_rows * planes_per_row];
            measure_zskip(prefix, planes_per_row, &x_rot, padded_cols)?
        };
        let fractal = FractalCrystal::compress(&all_planes)?;
        let fractal_bytes = fractal.compressed_bytes();
        let (arena_offset, handle) =
            commit_crystal_planes(arena, self.epoch_id, name, all_planes)?;

        Ok((
            LayerCrystallizationTelemetry {
                tensor_name: name.to_string(),
                rows,
                cols,
                source_dtype: format!("{dtype:?}"),
                source_bytes,
                trit_plane_bytes,
                fractal_bytes,
                no_jev_cosine_sim: metric_no_jev_cos,
                jev_cosine_sim: metric_jev_cos,
                no_jev_rel_error: metric_no_jev_err,
                jev_rel_error: metric_jev_err,
                zero_skipped_pct,
                lane_zero_skipped_pct,
                peak_working_ram_bytes,
                arena_offset,
                row_scales,
            },
            handle,
        ))
    }
}

fn estimate_full_tensor_peak_bytes(rows: usize, cols: usize) -> usize {
    let padded = pad_to_block64(cols);
    let batch = 8usize;
    // w + no_jev + w_rot + ste_latent + x_rot + 3*y ≈ ~5 full mats + small probes
    let floats = rows
        .saturating_mul(cols)
        .saturating_mul(4)
        .saturating_add(rows.saturating_mul(padded))
        .saturating_add(batch.saturating_mul(padded))
        .saturating_add(batch.saturating_mul(rows).saturating_mul(3));
    floats.saturating_mul(std::mem::size_of::<f32>())
}

fn commit_crystal_planes(
    arena: &mut EpochArena,
    epoch_id: u16,
    name: &str,
    planes: Vec<TritPlane64>,
) -> Result<(u32, HubHandle), FoundryError> {
    let vacant = vec![TritPlane64::ZERO; planes.len()];
    let arena_offset = arena.alloc_planes(&vacant)?;
    let handle = HubHandle::from_typed(epoch_id, HubType::DenseTernary, arena_offset);
    let mut hub = CrystallizedHub::new(handle, name, vacant)
        .map_err(|e| FoundryError::Core(e.to_string()))?;
    EpitaxialAppend::new(planes)
        .apply(&mut hub, &[])
        .map_err(|e| FoundryError::Core(e.to_string()))?;
    hub.commit_to_cow_arena(arena)
        .map_err(|e| FoundryError::Core(e.to_string()))?;
    Ok((arena_offset, handle))
}

fn measure_zskip(
    planes: &[TritPlane64],
    planes_per_row: usize,
    x_rot: &[f32],
    padded_cols: usize,
) -> Result<(f32, f32), FoundryError> {
    let x_probe_planes = pack_probe_planes(x_rot, padded_cols)?;
    let mut skipped_total = 0usize;
    let mut blocks_total = 0usize;
    let mut active_mac_lanes = 0u64;
    for row_planes in planes.chunks_exact(planes_per_row) {
        let (_dot, skipped, trap) = tdot_zskip_slice(row_planes, &x_probe_planes)?;
        if trap {
            return Err(FoundryError::Core("unexpected hardware trap".into()));
        }
        for (w_p, s_p) in row_planes.iter().zip(x_probe_planes.iter()) {
            active_mac_lanes += (w_p.nz & s_p.nz).count_ones() as u64;
        }
        skipped_total += skipped;
        blocks_total += planes_per_row;
    }
    let zero_skipped_pct = if blocks_total == 0 {
        0.0
    } else {
        (skipped_total as f32) * 100.0 / (blocks_total as f32)
    };
    let total_lanes = (blocks_total as u64) * 64;
    let lane_zero_skipped_pct = if total_lanes == 0 {
        0.0
    } else {
        ((total_lanes - active_mac_lanes) as f32) * 100.0 / (total_lanes as f32)
    };
    Ok((zero_skipped_pct, lane_zero_skipped_pct))
}

fn build_probe_batch(batch: usize, cols: usize) -> Vec<f32> {
    let mut x = Vec::with_capacity(batch * cols);
    for b in 0..batch {
        for c in 0..cols {
            // Include sparse activations + mild channel outliers matching real hidden states
            let v = if ((b + c) % 4) == 0 {
                0.0
            } else {
                ((b as f32 * 0.7 + c as f32 * 0.13).cos()) * 0.45
            };
            let outlier = if c == 11 || c == 137 { 3.5 } else { 0.0 };
            x.push(v + outlier);
        }
    }
    x
}

pub fn optimal_ternary_row_scale(row: &[f32]) -> f32 {
    let tau = absmean_threshold(row);
    let mut sum_abs = 0.0f32;
    let mut active = 0usize;
    for &w in row {
        if w.abs() > tau {
            sum_abs += w.abs();
            active += 1;
        }
    }
    if active == 0 {
        0.0
    } else {
        sum_abs / (active as f32)
    }
}

fn quantize_rows_with_scale(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    for row in w.chunks_exact(cols) {
        let tau = absmean_threshold(row);
        let scale = optimal_ternary_row_scale(row);
        for &val in row {
            let q = if val > tau {
                scale
            } else if val < -tau {
                -scale
            } else {
                0.0
            };
            out.push(q);
        }
    }
    out
}

fn matmul_x_wt(x: &[f32], batch: usize, cols: usize, w: &[f32], rows: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; batch * rows];
    for b in 0..batch {
        let xb = &x[b * cols..(b + 1) * cols];
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += xb[c] * wr[c];
            }
            y[b * rows + r] = acc;
        }
    }
    y
}

fn eval_scaled_crystal_matmul(
    planes: &[TritPlane64],
    planes_per_row: usize,
    rows: usize,
    row_scales: &[f32],
    x_rot: &[f32],
    batch: usize,
    padded_cols: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; batch * rows];
    for r in 0..rows {
        let scale = row_scales[r];
        let row_planes = &planes[r * planes_per_row..(r + 1) * planes_per_row];
        // Unpack row trits once per row for f32 activation evaluation
        let mut row_trits = vec![0.0f32; padded_cols];
        for (p_idx, plane) in row_planes.iter().enumerate() {
            let decoded = plane.to_trits();
            let base = p_idx * 64;
            for k in 0..64 {
                if base + k < padded_cols {
                    row_trits[base + k] = (decoded[k].unwrap_or(0) as f32) * scale;
                }
            }
        }
        for b in 0..batch {
            let xb = &x_rot[b * padded_cols..(b + 1) * padded_cols];
            let mut acc = 0.0f32;
            for c in 0..padded_cols {
                acc += xb[c] * row_trits[c];
            }
            y[b * rows + r] = acc;
        }
    }
    y
}

fn pack_probe_planes(x_rot: &[f32], padded_cols: usize) -> Result<Vec<TritPlane64>, FoundryError> {
    let first_row = &x_rot[..padded_cols];
    let tau = absmean_threshold(first_row);
    let trits = quantize_ternary(first_row, tau);
    pack_trits_to_planes(&trits)
}

fn matmul_accuracy_metrics(reference: &[f32], approx: &[f32]) -> (f32, f32) {
    let mut dot = 0.0f64;
    let mut norm_ref = 0.0f64;
    let mut norm_app = 0.0f64;
    let mut diff_sq = 0.0f64;

    for (&r, &a) in reference.iter().zip(approx.iter()) {
        let rf = r as f64;
        let af = a as f64;
        dot += rf * af;
        norm_ref += rf * rf;
        norm_app += af * af;
        let d = rf - af;
        diff_sq += d * d;
    }

    let denom = norm_ref.sqrt() * norm_app.sqrt();
    let cos = if denom <= 1e-12 { 0.0 } else { dot / denom };
    let rel_err = if norm_ref <= 1e-12 {
        0.0
    } else {
        (diff_sq.sqrt() / norm_ref.sqrt()) as f32
    };
    (cos as f32, rel_err)
}
