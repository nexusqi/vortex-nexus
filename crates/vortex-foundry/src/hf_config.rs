use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::FoundryError;

/// Subset of HuggingFace `config.json` fields needed to absorb Llama/Qwen/SmolLM-class donors.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HuggingFaceModelConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default)]
    pub hidden_size: Option<usize>,
    #[serde(default)]
    pub intermediate_size: Option<usize>,
    #[serde(default)]
    pub num_hidden_layers: Option<usize>,
    #[serde(default)]
    pub num_attention_heads: Option<usize>,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub vocab_size: Option<usize>,
    #[serde(default)]
    pub rms_norm_eps: Option<f64>,
    /// Rotary base frequency (Llama/SmolLM2/Qwen). Defaults to `10000.0` when absent.
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
}

impl HuggingFaceModelConfig {
    pub fn from_json_str(raw: &str) -> Result<Self, FoundryError> {
        serde_json::from_str(raw).map_err(|e| FoundryError::Safetensors(format!("config.json: {e}")))
    }

    pub fn load(path: &Path) -> Result<Self, FoundryError> {
        let raw = fs::read_to_string(path).map_err(|e| FoundryError::Safetensors(e.to_string()))?;
        Self::from_json_str(&raw)
    }

    pub fn hidden_size(&self) -> Option<usize> {
        self.hidden_size
    }

    pub fn intermediate_size(&self) -> Option<usize> {
        self.intermediate_size
    }

    pub fn num_hidden_layers(&self) -> Option<usize> {
        self.num_hidden_layers
    }

    pub fn num_attention_heads(&self) -> Option<usize> {
        self.num_attention_heads
    }

    pub fn num_key_value_heads(&self) -> Option<usize> {
        self.num_key_value_heads
            .or(self.num_attention_heads)
    }

    pub fn vocab_size(&self) -> Option<usize> {
        self.vocab_size
    }

    pub fn tie_word_embeddings(&self) -> bool {
        self.tie_word_embeddings.unwrap_or(false)
    }

    pub fn rms_norm_eps(&self) -> f32 {
        self.rms_norm_eps.unwrap_or(1e-5) as f32
    }

    pub fn rope_theta(&self) -> f32 {
        self.rope_theta.unwrap_or(10_000.0) as f32
    }
}

/// Resolved absorb target: primary `.safetensors` file + optional adjacent HF metadata.
#[derive(Clone, Debug)]
pub struct ResolvedDonorPaths {
    pub safetensors_path: PathBuf,
    pub config_path: Option<PathBuf>,
    pub tokenizer_path: Option<PathBuf>,
    pub model_dir: PathBuf,
}

/// Resolves `/absorb <dir_or_safetensors_path>` into a concrete weight file + optional `config.json`.
pub fn resolve_donor_paths(path: &Path) -> Result<ResolvedDonorPaths, FoundryError> {
    if path.is_file() {
        let model_dir = path
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        return Ok(ResolvedDonorPaths {
            safetensors_path: path.to_path_buf(),
            config_path: existing_join(&model_dir, "config.json"),
            tokenizer_path: existing_join(&model_dir, "tokenizer.json"),
            model_dir,
        });
    }
    if !path.is_dir() {
        return Err(FoundryError::Safetensors(format!(
            "absorb path does not exist: {}",
            path.display()
        )));
    }

    let mut candidates = Vec::new();
    for entry in fs::read_dir(path).map_err(|e| FoundryError::Safetensors(e.to_string()))? {
        let entry = entry.map_err(|e| FoundryError::Safetensors(e.to_string()))?;
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            candidates.push(p);
        }
    }
    candidates.sort();
    if candidates.is_empty() {
        return Err(FoundryError::Safetensors(format!(
            "no .safetensors file found in {}",
            path.display()
        )));
    }
    // Prefer a single consolidated file; otherwise take the first shard.
    let preferred = candidates
        .iter()
        .find(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            name == "model.safetensors" || name.contains("model-00001") || !name.contains("-of-")
        })
        .cloned()
        .unwrap_or_else(|| candidates[0].clone());

    Ok(ResolvedDonorPaths {
        safetensors_path: preferred,
        config_path: existing_join(path, "config.json"),
        tokenizer_path: existing_join(path, "tokenizer.json"),
        model_dir: path.to_path_buf(),
    })
}

fn existing_join(dir: &Path, name: &str) -> Option<PathBuf> {
    let p = dir.join(name);
    p.exists().then_some(p)
}

/// Maps HuggingFace / Vortex tensor aliases onto the canonical synthetic donor key used by
/// [`crate::DonorCrystalGraph`] assembly (`layers.{i}.attn_q.weight`, …).
pub fn canonicalize_donor_tensor_name(name: &str) -> String {
    // Already synthetic
    if name.starts_with("layers.") {
        return name.to_string();
    }

    // HF Llama/Qwen/SmolLM: model.layers.{i}.self_attn.q_proj.weight
    if let Some(rest) = name.strip_prefix("model.layers.") {
        let mut parts = rest.splitn(2, '.');
        if let (Some(idx), Some(tail)) = (parts.next(), parts.next()) {
            let mapped = match tail {
                "self_attn.q_proj.weight" => Some("attn_q.weight"),
                "self_attn.k_proj.weight" => Some("attn_k.weight"),
                "self_attn.v_proj.weight" => Some("attn_v.weight"),
                "self_attn.o_proj.weight" => Some("attn_out.weight"),
                "mlp.gate_proj.weight" => Some("mlp_gate.weight"),
                "mlp.up_proj.weight" => Some("mlp_up.weight"),
                "mlp.down_proj.weight" => Some("mlp_down.weight"),
                "input_layernorm.weight" => Some("input_layernorm.weight"),
                "post_attention_layernorm.weight" => Some("post_attention_layernorm.weight"),
                _ => None,
            };
            if let Some(proj) = mapped {
                return format!("layers.{idx}.{proj}");
            }
        }
    }

    match name {
        "model.norm.weight" => "model.norm.weight".to_string(),
        "model.embed_tokens.weight" => "model.embed_tokens.weight".to_string(),
        "lm_head.weight" => "lm_head.weight".to_string(),
        other => other.to_string(),
    }
}

/// Alternative HF aliases for a given synthetic projection key.
pub fn donor_tensor_aliases(layer_idx: usize, synth_suffix: &str) -> Vec<String> {
    let mut out = vec![format!("layers.{layer_idx}.{synth_suffix}.weight")];
    let hf = match synth_suffix {
        "attn_q" => Some("self_attn.q_proj.weight"),
        "attn_k" => Some("self_attn.k_proj.weight"),
        "attn_v" => Some("self_attn.v_proj.weight"),
        "attn_out" => Some("self_attn.o_proj.weight"),
        "mlp_gate" => Some("mlp.gate_proj.weight"),
        "mlp_up" => Some("mlp.up_proj.weight"),
        "mlp_down" => Some("mlp.down_proj.weight"),
        "input_layernorm" => Some("input_layernorm.weight"),
        "post_attention_layernorm" => Some("post_attention_layernorm.weight"),
        _ => None,
    };
    if let Some(tail) = hf {
        out.push(format!("model.layers.{layer_idx}.{tail}"));
        if synth_suffix == "input_layernorm" || synth_suffix == "post_attention_layernorm" {
            out.push(format!("layers.{layer_idx}.{tail}"));
        }
    }
    out
}

/// Loads a 1D RMSNorm γ vector from a teacher checkpoint (falls back to ones).
pub fn load_rmsnorm_gamma(
    teacher: &crate::SafetensorsTeacher,
    names: &[&str],
    dim: usize,
) -> Vec<f32> {
    for name in names {
        if let Ok((shape, data)) = teacher.extract_f32(name) {
            if (shape == [dim] || shape == [1, dim] || (shape.len() == 1 && shape[0] == dim))
                && data.len() == dim
            {
                return data;
            }
        }
    }
    vec![1.0f32; dim]
}
