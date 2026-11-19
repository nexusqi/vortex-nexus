use std::collections::HashMap;
use std::fs;
use std::path::Path;

use safetensors::tensor::{Dtype, TensorView};

use crate::error::FoundryError;
use crate::teacher::f32_to_bf16;

/// Compact HuggingFace-shaped donor used by Milestone 13 E2E when no real SmolLM2 folder exists.
#[derive(Clone, Debug)]
pub struct MiniHfDonorSpec {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
}

impl Default for MiniHfDonorSpec {
    fn default() -> Self {
        Self {
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            vocab_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 100_000.0,
            tie_word_embeddings: true,
        }
    }
}

fn ternary_friendly_matrix(rows: usize, cols: usize, seed: u64) -> (Vec<f32>, Vec<u8>) {
    let mut f32_vals = Vec::with_capacity(rows * cols);
    let mut bf16 = Vec::with_capacity(rows * cols * 2);
    let mut state = seed | 1;
    for r in 0..rows {
        let row_scale = 0.11 + 0.02 * ((r % 5) as f32);
        for c in 0..cols {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let raw = match (r * 13 + c * 17 + state as usize) % 5 {
                0 | 1 => 1.0f32,
                2 | 3 => -1.0f32,
                _ => 0.0f32,
            };
            let v = row_scale * raw;
            let bits = f32_to_bf16(v);
            // Store the BF16-quantized f32 so reference & teacher agree bit-exactly.
            let recovered = f32::from_bits((bits as u32) << 16);
            f32_vals.push(recovered);
            bf16.extend_from_slice(&bits.to_le_bytes());
        }
    }
    (f32_vals, bf16)
}

fn ones_gamma(dim: usize, scale: f32) -> (Vec<f32>, Vec<u8>) {
    let f32_vals = vec![scale; dim];
    let mut bf16 = Vec::with_capacity(dim * 2);
    for &v in &f32_vals {
        bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    (f32_vals, bf16)
}

/// Writes `config.json`, a minimal `tokenizer.json`, and `model.safetensors` with full Llama/SmolLM2
/// tensor layout including layernorm γ weights.
pub fn write_mini_hf_donor_directory(
    dir: &Path,
    spec: &MiniHfDonorSpec,
) -> Result<HashMap<String, Vec<f32>>, FoundryError> {
    fs::create_dir_all(dir).map_err(|e| FoundryError::Safetensors(e.to_string()))?;

    let config = format!(
        r#"{{
  "model_type": "llama",
  "hidden_size": {},
  "intermediate_size": {},
  "num_hidden_layers": {},
  "num_attention_heads": {},
  "num_key_value_heads": {},
  "vocab_size": {},
  "rms_norm_eps": {},
  "rope_theta": {},
  "tie_word_embeddings": {}
}}"#,
        spec.hidden_size,
        spec.intermediate_size,
        spec.num_hidden_layers,
        spec.num_attention_heads,
        spec.num_key_value_heads,
        spec.vocab_size,
        spec.rms_norm_eps,
        spec.rope_theta,
        spec.tie_word_embeddings
    );
    fs::write(dir.join("config.json"), config)
        .map_err(|e| FoundryError::Safetensors(e.to_string()))?;

    // Minimal HF tokenizer.json (byte-level-ish vocab stubs)
    let mut vocab = String::from("{\"<pad>\":0,\"<unk>\":1");
    for i in 2..spec.vocab_size.min(256) {
        vocab.push_str(&format!(",\"tok{i}\":{i}"));
    }
    vocab.push('}');
    let tok_json = format!(
        r#"{{"model":{{"type":"BPE","vocab":{vocab},"merges":[]}},"added_tokens":[]}}"#
    );
    fs::write(dir.join("tokenizer.json"), tok_json)
        .map_err(|e| FoundryError::Safetensors(e.to_string()))?;

    let d = spec.hidden_size;
    let ffn = spec.intermediate_size;
    let kv = (d / spec.num_attention_heads) * spec.num_key_value_heads;
    let vocab = spec.vocab_size;

    let mut f32_store: HashMap<String, Vec<f32>> = HashMap::new();
    let mut tensors: HashMap<String, (Dtype, Vec<usize>, Vec<u8>)> = HashMap::new();

    let push_2d = |store: &mut HashMap<String, Vec<f32>>,
                   tensors: &mut HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
                   name: &str,
                   rows: usize,
                   cols: usize,
                   seed: u64| {
        let (f32_vals, bytes) = ternary_friendly_matrix(rows, cols, seed);
        store.insert(name.to_string(), f32_vals);
        tensors.insert(name.to_string(), (Dtype::BF16, vec![rows, cols], bytes));
    };
    let push_1d = |store: &mut HashMap<String, Vec<f32>>,
                   tensors: &mut HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
                   name: &str,
                   dim: usize,
                   scale: f32| {
        let (f32_vals, bytes) = ones_gamma(dim, scale);
        store.insert(name.to_string(), f32_vals);
        tensors.insert(name.to_string(), (Dtype::BF16, vec![dim], bytes));
    };

    push_2d(
        &mut f32_store,
        &mut tensors,
        "model.embed_tokens.weight",
        vocab,
        d,
        0xE1,
    );
    push_1d(&mut f32_store, &mut tensors, "model.norm.weight", d, 1.05);

    for layer in 0..spec.num_hidden_layers {
        let seed = 0xA0 + layer as u64;
        push_2d(
            &mut f32_store,
            &mut tensors,
            &format!("model.layers.{layer}.self_attn.q_proj.weight"),
            d,
            d,
            seed + 1,
        );
        push_2d(
            &mut f32_store,
            &mut tensors,
            &format!("model.layers.{layer}.self_attn.k_proj.weight"),
            kv,
            d,
            seed + 2,
        );
        push_2d(
            &mut f32_store,
            &mut tensors,
            &format!("model.layers.{layer}.self_attn.v_proj.weight"),
            kv,
            d,
            seed + 3,
        );
        push_2d(
            &mut f32_store,
            &mut tensors,
            &format!("model.layers.{layer}.self_attn.o_proj.weight"),
            d,
            d,
            seed + 4,
        );
        push_2d(
            &mut f32_store,
            &mut tensors,
            &format!("model.layers.{layer}.mlp.gate_proj.weight"),
            ffn,
            d,
            seed + 5,
        );
        push_2d(
            &mut f32_store,
            &mut tensors,
            &format!("model.layers.{layer}.mlp.up_proj.weight"),
            ffn,
            d,
            seed + 6,
        );
        push_2d(
            &mut f32_store,
            &mut tensors,
            &format!("model.layers.{layer}.mlp.down_proj.weight"),
            d,
            ffn,
            seed + 7,
        );
        push_1d(
            &mut f32_store,
            &mut tensors,
            &format!("model.layers.{layer}.input_layernorm.weight"),
            d,
            1.02 + 0.01 * layer as f32,
        );
        push_1d(
            &mut f32_store,
            &mut tensors,
            &format!("model.layers.{layer}.post_attention_layernorm.weight"),
            d,
            0.98 + 0.01 * layer as f32,
        );
    }

    if !spec.tie_word_embeddings {
        push_2d(
            &mut f32_store,
            &mut tensors,
            "lm_head.weight",
            vocab,
            d,
            0xBEEF,
        );
    }

    // Materialize safetensors: TensorView borrows bytes, so keep buffers alive.
    let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = tensors
        .into_iter()
        .map(|(n, (dt, sh, b))| (n, dt, sh, b))
        .collect();
    owned.sort_by(|a, b| a.0.cmp(&b.0));

    let views: HashMap<String, TensorView> = owned
        .iter()
        .map(|(n, dt, sh, b)| {
            (
                n.clone(),
                TensorView::new(*dt, sh.clone(), b).expect("tensor view"),
            )
        })
        .collect();
    let serialized = safetensors::serialize(&views, &None)
        .map_err(|e| FoundryError::Safetensors(e.to_string()))?;
    fs::write(dir.join("model.safetensors"), serialized)
        .map_err(|e| FoundryError::Safetensors(e.to_string()))?;

    Ok(f32_store)
}
