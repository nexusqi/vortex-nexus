use std::collections::HashMap;
use std::path::PathBuf;

use safetensors::tensor::{Dtype, TensorView};
use vortex_daemon::{execute_repl_command, ResonanceConfig, VortexResonanceEngine};
use vortex_foundry::{bf16_to_f32, f32_to_bf16};

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("vortex_m10_absorb_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

fn make_bf16_tensor(rows: usize, cols: usize, seed: u64, boost_row: Option<usize>) -> (Vec<f32>, Vec<u8>) {
    let mut f32_vals = Vec::with_capacity(rows * cols);
    let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
    let mut state = seed | 1;

    // Structured donor weights (matching crystallized/BitNet-1.58b / Hadamard-friendly teacher
    // distribution with systematic channel scale) stored in standard BF16 format.
    for r in 0..rows {
        let row_scale = 0.14 + 0.04 * ((r % 5) as f32);
        for c in 0..cols {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let raw_t = match (r * 7 + c * 13 + (state as usize)) % 5 {
                0 | 1 => 1.0f32,
                2 | 3 => -1.0f32,
                _ => 0.0f32,
            };
            let val = if boost_row == Some(r) {
                row_scale * raw_t + 0.85
            } else {
                row_scale * raw_t
            };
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
fn milestone10_absorb_execution() {
    let sandbox = unique_dir("exec");
    std::fs::create_dir_all(&sandbox).unwrap();

    let d = 128usize;
    let ffn = 128usize;
    let vocab = 64usize;
    let n_heads = 4usize;
    let target_donor_token = 42usize;

    // 1. Build a real 2-layer BF16 .safetensors donor checkpoint with embeddings + LM head
    //    and a strongly steered row at `target_donor_token` in `lm_head.weight`.
    let (emb_f32, emb_bytes) = make_bf16_tensor(vocab, d, 0xA11CE, None);
    let (mut lm_f32, lm_bytes) = make_bf16_tensor(vocab, d, 0xB0B0, None);

    struct RefLayer {
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        wg: Vec<f32>,
        wu: Vec<f32>,
        wd: Vec<f32>,
    }

    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), vec![vocab, d], emb_bytes),
        ("lm_head.weight".into(), vec![vocab, d], lm_bytes),
    ];
    let mut ref_layers = Vec::new();

    for l in 0..2usize {
        let (wq, wq_b) = make_bf16_tensor(d, d, 0x1000 + l as u64, None);
        let (wk, wk_b) = make_bf16_tensor(d, d, 0x2000 + l as u64, None);
        let (wv, wv_b) = make_bf16_tensor(d, d, 0x3000 + l as u64, None);
        let (wo, wo_b) = make_bf16_tensor(d, d, 0x4000 + l as u64, None);
        let (wg, wg_b) = make_bf16_tensor(ffn, d, 0x5000 + l as u64, None);
        let (wu, wu_b) = make_bf16_tensor(ffn, d, 0x6000 + l as u64, None);
        let (wd, wd_b) = make_bf16_tensor(d, ffn, 0x7000 + l as u64, None);

        raw_tensors.push((format!("layers.{l}.attn_q.weight"), vec![d, d], wq_b));
        raw_tensors.push((format!("layers.{l}.attn_k.weight"), vec![d, d], wk_b));
        raw_tensors.push((format!("layers.{l}.attn_v.weight"), vec![d, d], wv_b));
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

    let mut views = HashMap::new();
    for (name, shape, bytes) in &raw_tensors {
        views.insert(
            name.clone(),
            TensorView::new(Dtype::BF16, shape.clone(), bytes).unwrap(),
        );
    }
    let st_bytes = safetensors::serialize(&views, &None).unwrap();
    let donor_path = sandbox.join("full_donor.safetensors");
    std::fs::write(&donor_path, st_bytes).unwrap();

    // 2. Compute exact BF16 reference logits for prompt token = 7
    let prompt_tok = 7usize;
    let mut hidden = emb_f32[prompt_tok * d..(prompt_tok + 1) * d].to_vec();
    for l in &ref_layers {
        let norm = rmsnorm(&hidden);
        let q = matvec(&l.wq, d, d, &norm);
        let k = matvec(&l.wk, d, d, &norm);
        let v = matvec(&l.wv, d, d, &norm);
        let head_dim = d / n_heads;
        let inv_sqrt = 1.0f32 / (head_dim as f32).sqrt();
        let mut ctx = vec![0.0f32; d];
        for h in 0..n_heads {
            let hs = h * head_dim;
            let mut score = 0.0f32;
            for j in 0..head_dim {
                score += q[hs + j] * k[hs + j];
            }
            let g = 1.0 / (1.0 + (-(score * inv_sqrt)).exp());
            for j in 0..head_dim {
                ctx[hs + j] = g * v[hs + j];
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
    // Align row `target_donor_token` of lm_head with `norm_final` so the BF16 donor strongly predicts token 42
    for c in 0..d {
        let steered = bf16_to_f32(f32_to_bf16(norm_final[c] * 0.45));
        lm_f32[target_donor_token * d + c] = steered;
        let bits = f32_to_bf16(steered);
        let idx = (target_donor_token * d + c) * 2;
        raw_tensors[1].2[idx..idx + 2].copy_from_slice(&bits.to_le_bytes());
    }
    // Re-serialize .safetensors with the steered BF16 lm_head row
    let mut views = HashMap::new();
    for (name, shape, bytes) in &raw_tensors {
        views.insert(
            name.clone(),
            TensorView::new(Dtype::BF16, shape.clone(), bytes).unwrap(),
        );
    }
    let st_bytes = safetensors::serialize(&views, &None).unwrap();
    std::fs::write(&donor_path, st_bytes).unwrap();

    let bf16_ref_logits = matvec(&lm_f32, vocab, d, &norm_final);
    let bf16_argmax = bf16_ref_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(bf16_argmax, target_donor_token);

    // 3. Boot VortexResonanceEngine and absorb the donor via `/absorb`
    let mut engine = VortexResonanceEngine::bootstrap(
        ResonanceConfig {
            vocab_size: vocab,
            d_model: d,
            n_layers: 1,
            n_heads,
            ffn_dim: ffn,
            ste_steps: 2,
        },
        None,
        &sandbox,
    )
    .unwrap();

    let snap_path = sandbox.join("donor_snap.vortex");
    let absorb_msg = execute_repl_command(
        &mut engine,
        &format!("/absorb {}", donor_path.display()),
        &snap_path,
    )
    .unwrap()
    .unwrap();
    eprintln!("\n[milestone10_absorb_execution] {absorb_msg}");
    assert!(engine.donor_graph().is_some());

    // 4. Execute forward pass on absorbed DonorCrystalGraph and verify > 0.98 logits cosine similarity!
    let (next_toks, donor_logits, _) = engine.forward_batch(&[&[prompt_tok as u16]]).unwrap();
    let cos = cosine_sim(&bf16_ref_logits, &donor_logits);
    eprintln!(
        "  BF16 vs Crystallized Donor Logits Cosine Similarity: {:.4} (next_tok={} vs target={})",
        cos, next_toks[0], target_donor_token
    );

    assert!(
        cos > 0.98,
        "expected absorbed donor logits cosine similarity > 0.98 vs BF16 reference, got {cos}"
    );
    assert_eq!(next_toks[0] as usize, target_donor_token);

    let _ = std::fs::remove_dir_all(&sandbox);
}
