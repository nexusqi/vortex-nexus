use std::collections::HashMap;
use std::path::PathBuf;

use safetensors::tensor::{Dtype, TensorView};
use vortex_foundry::{
    canonicalize_donor_tensor_name, f16_to_f32, f32_to_bf16, resolve_donor_paths,
    HuggingFaceModelConfig, SafetensorsTeacher, StreamingModelCrystallizer,
    SyntheticCheckpointConfig,
};

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "vortex_m12_hf_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    let _ = std::fs::create_dir_all(&p);
    p
}

#[test]
fn milestone12_hf_config_and_dtype_absorb() {
    let dir = unique_dir("cfg");
    let cfg_json = r#"{
        "model_type": "qwen2",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 128,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true
    }"#;
    let cfg_path = dir.join("config.json");
    std::fs::write(&cfg_path, cfg_json).unwrap();

    let parsed = HuggingFaceModelConfig::load(&cfg_path).unwrap();
    assert_eq!(parsed.hidden_size(), Some(64));
    assert_eq!(parsed.intermediate_size(), Some(128));
    assert_eq!(parsed.num_hidden_layers(), Some(3));
    assert_eq!(parsed.num_attention_heads(), Some(4));
    assert_eq!(parsed.num_key_value_heads(), Some(2));
    assert_eq!(parsed.vocab_size(), Some(128));
    assert!(parsed.tie_word_embeddings());
    assert!((parsed.rms_norm_eps() - 1e-6).abs() < 1e-12);

    assert_eq!(
        canonicalize_donor_tensor_name("model.layers.2.self_attn.q_proj.weight"),
        "layers.2.attn_q.weight"
    );
    assert_eq!(
        canonicalize_donor_tensor_name("model.layers.0.mlp.down_proj.weight"),
        "layers.0.mlp_down.weight"
    );

    let f32_w: Vec<f32> = (0..64).map(|i| ((i % 7) as f32) * 0.01 - 0.03).collect();
    let f32_bytes: Vec<u8> = f32_w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f16_bits: Vec<u16> = f32_w
        .iter()
        .map(|&v| {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32;
            let mant = (bits >> 13) & 0x3FF;
            if exp == 0 {
                sign
            } else {
                let e = exp - 127 + 15;
                if e <= 0 {
                    sign
                } else if e >= 31 {
                    sign | 0x7C00
                } else {
                    sign | ((e as u16) << 10) | (mant as u16)
                }
            }
        })
        .collect();
    let f16_bytes: Vec<u8> = f16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let bf16_bits: Vec<u16> = f32_w.iter().map(|&v| f32_to_bf16(v)).collect();
    let bf16_bytes: Vec<u8> = bf16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();

    let mut tensors = HashMap::new();
    tensors.insert(
        "layers.0.attn_q.weight".to_string(),
        TensorView::new(Dtype::F32, vec![8, 8], &f32_bytes).unwrap(),
    );
    tensors.insert(
        "layers.0.attn_k.weight".to_string(),
        TensorView::new(Dtype::F16, vec![8, 8], &f16_bytes).unwrap(),
    );
    tensors.insert(
        "layers.0.attn_v.weight".to_string(),
        TensorView::new(Dtype::BF16, vec![8, 8], &bf16_bytes).unwrap(),
    );

    let serialized = safetensors::serialize(&tensors, &None).unwrap();
    let st_path = dir.join("model.safetensors");
    std::fs::write(&st_path, &serialized).unwrap();

    let resolved = resolve_donor_paths(&dir).unwrap();
    assert_eq!(resolved.safetensors_path, st_path);
    assert!(resolved.config_path.is_some());

    let teacher = SafetensorsTeacher::open(&st_path).unwrap();
    let (_, a) = teacher.extract_f32("layers.0.attn_q.weight").unwrap();
    let (_, b) = teacher.extract_f32("layers.0.attn_k.weight").unwrap();
    let (_, c) = teacher.extract_f32("layers.0.attn_v.weight").unwrap();
    assert_eq!(a.len(), 64);
    assert_eq!(b.len(), 64);
    assert_eq!(c.len(), 64);
    let _ = f16_to_f32(f16_bits[0]);
    assert!(c.iter().any(|x| x.abs() > 0.0) || a.iter().any(|x| x.abs() > 0.0));

    let crystallizer = StreamingModelCrystallizer::default();
    let (_arena, report) = crystallizer
        .crystallize_checkpoint(&st_path, false, &SyntheticCheckpointConfig::default())
        .unwrap();
    assert_eq!(report.layers.len(), 3);
    assert!(report.max_peak_working_ram_bytes < 64 * 1024 * 1024);
}
