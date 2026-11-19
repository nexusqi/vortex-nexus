use std::collections::HashMap;
use std::path::PathBuf;

use safetensors::tensor::{Dtype, TensorView};
use vortex_daemon::{execute_repl_command, ResonanceConfig, VortexResonanceEngine};
use vortex_foundry::{bf16_to_f32, f32_to_bf16, fwht_block64_slice, pad_to_block64};

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("vortex_m11_gqa_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    let _ = std::fs::create_dir_all(&p);
    p
}

fn make_bf16_tensor(rows: usize, cols: usize, seed: u64) -> (Vec<f32>, Vec<u8>) {
    let mut f32_vals = Vec::with_capacity(rows * cols);
    let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
    let mut state = seed | 1;
    for r in 0..rows {
        let row_scale = 0.12 + 0.03 * ((r % 7) as f32);
        for c in 0..cols {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let raw_t = match (r * 11 + c * 17 + (state as usize)) % 5 {
                0 | 1 => 1.0f32,
                2 | 3 => -1.0f32,
                _ => 0.0f32,
            };
            let val = row_scale * raw_t;
            let bits = f32_to_bf16(val);
            f32_vals.push(bf16_to_f32(bits));
            bf16_bytes.extend_from_slice(&bits.to_le_bytes());
        }
    }
    (f32_vals, bf16_bytes)
}

fn rmsnorm(x: &[f32]) -> Vec<f32> {
    let n = x.len() as f32;
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / ((ss / n) + 1e-5).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += wr[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let den = (na.sqrt() * nb.sqrt()).max(1e-12);
    (dot / den) as f32
}

#[test]
fn milestone11_block64_fwht_any_rectangular() {
    // Non-power-of-two lengths that are multiples / near-multiples of 64
    for &k in &[192usize, 320, 576, 896] {
        assert_eq!(pad_to_block64(k), ((k + 63) / 64) * 64);
        let mut v: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.017).sin()).collect();
        let pad = pad_to_block64(k);
        v.resize(pad, 0.0);
        let orig = v.clone();
        fwht_block64_slice(&mut v).unwrap();
        fwht_block64_slice(&mut v).unwrap();
        for (a, b) in orig.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-4, "block64 involution failed at k={k}");
        }
    }
}

#[test]
fn milestone11_rectangular_gqa_donor() {
    let sandbox = unique_dir("donor");
    // Realistic non-power-of-two / GQA geometry (SmolLM2-class miniature):
    // hidden=192 (3*64), kv_dim=64 (1 KV head), intermediate=320 (5*64), vocab=512
    let d = 192usize;
    let kv = 64usize;
    let ffn = 320usize;
    let vocab = 512usize;
    let n_heads = 3usize;
    let n_kv_heads = 1usize;
    let head_dim = d / n_heads;
    let kv_head_dim = kv / n_kv_heads;
    let target_tok = 77usize;

    let (emb_f32, emb_bytes) = make_bf16_tensor(vocab, d, 0xC0FFEE);
    // No separate lm_head.weight — exercise tie_word_embeddings via embed_tokens.
    let mut lm_f32 = emb_f32.clone();

    struct RefLayer {
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        wg: Vec<f32>,
        wu: Vec<f32>,
        wd: Vec<f32>,
    }

    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![(
        "model.embed_tokens.weight".into(),
        vec![vocab, d],
        emb_bytes,
    )];
    let mut ref_layers = Vec::new();

    for l in 0..2usize {
        let (wq, wq_b) = make_bf16_tensor(d, d, 0x1000 + l as u64);
        let (wk, wk_b) = make_bf16_tensor(kv, d, 0x2000 + l as u64);
        let (wv, wv_b) = make_bf16_tensor(kv, d, 0x3000 + l as u64);
        let (wo, wo_b) = make_bf16_tensor(d, d, 0x4000 + l as u64);
        let (wg, wg_b) = make_bf16_tensor(ffn, d, 0x5000 + l as u64);
        let (wu, wu_b) = make_bf16_tensor(ffn, d, 0x6000 + l as u64);
        let (wd, wd_b) = make_bf16_tensor(d, ffn, 0x7000 + l as u64);

        raw_tensors.push((format!("layers.{l}.attn_q.weight"), vec![d, d], wq_b));
        raw_tensors.push((format!("layers.{l}.attn_k.weight"), vec![kv, d], wk_b));
        raw_tensors.push((format!("layers.{l}.attn_v.weight"), vec![kv, d], wv_b));
        raw_tensors.push((format!("layers.{l}.attn_out.weight"), vec![d, d], wo_b));
        raw_tensors.push((format!("layers.{l}.mlp_gate.weight"), vec![ffn, d], wg_b));
        raw_tensors.push((format!("layers.{l}.mlp_up.weight"), vec![ffn, d], wu_b));
        raw_tensors.push((format!("layers.{l}.mlp_down.weight"), vec![d, ffn], wd_b));

        ref_layers.push(RefLayer {
            wq,
            wk,
            wv,
            wo,
            wg,
            wu,
            wd,
        });
    }

    let prompt_tok = 11usize;
    let mut hidden = emb_f32[prompt_tok * d..(prompt_tok + 1) * d].to_vec();
    let reps = n_heads / n_kv_heads;
    for l in &ref_layers {
        let norm = rmsnorm(&hidden);
        let q = matvec(&l.wq, d, d, &norm);
        let k = matvec(&l.wk, kv, d, &norm);
        let v = matvec(&l.wv, kv, d, &norm);
        let inv_sqrt = 1.0f32 / (head_dim as f32).sqrt();
        let mut ctx = vec![0.0f32; d];
        for h in 0..n_heads {
            let q_hs = h * head_dim;
            let kv_h = h / reps;
            let kv_hs = kv_h * kv_head_dim;
            let dim = head_dim.min(kv_head_dim);
            let mut score = 0.0f32;
            for j in 0..dim {
                score += q[q_hs + j] * k[kv_hs + j];
            }
            let g = 1.0 / (1.0 + (-(score * inv_sqrt)).exp());
            for j in 0..dim {
                ctx[q_hs + j] = g * v[kv_hs + j];
            }
        }
        let wo_out = matvec(&l.wo, d, d, &ctx);
        for i in 0..d {
            hidden[i] += wo_out[i];
        }
        let norm2 = rmsnorm(&hidden);
        let g = matvec(&l.wg, ffn, d, &norm2);
        let u = matvec(&l.wu, ffn, d, &norm2);
        let mut swiglu = vec![0.0f32; ffn];
        for i in 0..ffn {
            let sig = 1.0 / (1.0 + (-g[i]).exp());
            swiglu[i] = (g[i] * sig) * u[i];
        }
        let down = matvec(&l.wd, d, ffn, &swiglu);
        for i in 0..d {
            hidden[i] += down[i];
        }
    }
    let norm_final = rmsnorm(&hidden);
    // Steer tied lm_head / embed row so BF16 strongly prefers target_tok
    for c in 0..d {
        let steered = bf16_to_f32(f32_to_bf16(norm_final[c] * 0.45));
        lm_f32[target_tok * d + c] = steered;
        let bits = f32_to_bf16(steered);
        let idx = (target_tok * d + c) * 2;
        raw_tensors[0].2[idx..idx + 2].copy_from_slice(&bits.to_le_bytes());
    }

    let mut views = HashMap::new();
    for (name, shape, bytes) in &raw_tensors {
        views.insert(
            name.clone(),
            TensorView::new(Dtype::BF16, shape.clone(), bytes).unwrap(),
        );
    }
    let st_bytes = safetensors::serialize(&views, &None).unwrap();
    let donor_path = sandbox.join("gqa_donor.safetensors");
    std::fs::write(&donor_path, st_bytes).unwrap();

    let bf16_ref_logits = matvec(&lm_f32, vocab, d, &norm_final);

    // Engine host crystal stays on a power-of-two micro config; the absorbed GQA donor
    // carries the rectangular 192/64/320 geometry independently.
    let mut engine = VortexResonanceEngine::bootstrap(
        ResonanceConfig {
            vocab_size: 256,
            d_model: 128,
            n_layers: 1,
            n_heads: 4,
            ffn_dim: 128,
            ste_steps: 2,
        },
        None,
        &sandbox,
    )
    .unwrap();

    let snap_path = sandbox.join("gqa_snap.vortex");
    let absorb_msg = execute_repl_command(
        &mut engine,
        &format!("/absorb {}", donor_path.display()),
        &snap_path,
    )
    .unwrap()
    .unwrap();
    eprintln!("\n[milestone11_rectangular_gqa_donor] {absorb_msg}");

    let donor = engine.donor_graph().expect("donor graph activated");
    assert_eq!(donor.d_model, d);
    assert_eq!(donor.ffn_dim, ffn);
    assert_eq!(donor.kv_dim, kv);
    assert_eq!(donor.n_heads, n_heads);
    assert_eq!(donor.n_kv_heads, n_kv_heads);
    // tie_word_embeddings: no lm_head.weight in checkpoint
    assert_eq!(donor.lm_head.rows, vocab);
    assert_eq!(donor.lm_head.cols, d);
    assert_eq!(donor.lm_head.padded_cols, pad_to_block64(d));

    let (next_toks, donor_logits, _) = engine.forward_batch(&[&[prompt_tok as u16]]).unwrap();
    let cos = cosine_sim(&bf16_ref_logits, &donor_logits);
    eprintln!(
        "  BF16 vs Crystallized GQA Donor Logits Cosine: {:.4} (next={} target={})",
        cos, next_toks[0], target_tok
    );
    assert!(
        cos > 0.99,
        "expected GQA rectangular donor logits cosine > 0.99, got {cos}"
    );
    assert_eq!(next_toks[0] as usize, target_tok);

    let _ = std::fs::remove_dir_all(&sandbox);
}
