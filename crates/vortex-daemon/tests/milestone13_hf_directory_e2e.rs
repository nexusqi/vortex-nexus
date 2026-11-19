use std::path::{Path, PathBuf};
use std::time::Instant;

use vortex_daemon::{ResonanceConfig, VortexResonanceEngine};
use vortex_foundry::{
    fwht_align_matrix_rows_block64, write_mini_hf_donor_directory, HuggingFaceModelConfig,
    MiniHfDonorSpec,
};

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "vortex_m13_hf_e2e_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    let _ = std::fs::create_dir_all(&p);
    p
}

fn resolve_donor_dir(fixture_fallback: &Path) -> PathBuf {
    if let Ok(env) = std::env::var("VORTEX_HF_DONOR_DIR") {
        let p = PathBuf::from(env);
        if p.is_dir() {
            return p;
        }
    }
    let real = PathBuf::from("/Users/alexb/nexusqi/vortex-nexus/donors/smollm2-135m");
    if real.is_dir() {
        return real;
    }
    fixture_fallback.to_path_buf()
}

fn rmsnorm(src: &[f32], eps: f32, gamma: &[f32]) -> Vec<f32> {
    let n = src.len().max(1) as f32;
    let ss: f32 = src.iter().map(|&x| x * x).sum();
    let inv = 1.0f32 / ((ss / n) + eps).sqrt();
    src.iter()
        .enumerate()
        .map(|(i, &x)| x * inv * gamma.get(i).copied().unwrap_or(1.0))
        .collect()
}

/// Dense BF16 matmul in Block-64 FWHT space (matches donor crystallizer geometry).
fn matvec_fwht(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let (w_rot, pad) = fwht_align_matrix_rows_block64(w, rows, cols).unwrap();
    let (x_rot, pad_x) = fwht_align_matrix_rows_block64(x, 1, cols).unwrap();
    assert_eq!(pad, pad_x);
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let wr = &w_rot[r * pad..(r + 1) * pad];
        let mut acc = 0.0f32;
        for c in 0..pad {
            acc += wr[c] * x_rot[c];
        }
        out[r] = acc;
    }
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn apply_rope(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = (pos as f32) * freq;
            let (s, c) = angle.sin_cos();
            let e = base + 2 * i;
            let o = e + 1;
            if o >= base + head_dim {
                break;
            }
            let x0 = x[e];
            let x1 = x[o];
            x[e] = x0 * c - x1 * s;
            x[o] = x0 * s + x1 * c;
        }
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

fn bf16_reference_logits(
    weights: &std::collections::HashMap<String, Vec<f32>>,
    cfg: &HuggingFaceModelConfig,
    token: usize,
) -> Vec<f32> {
    let d = cfg.hidden_size().unwrap();
    let ffn = cfg.intermediate_size().unwrap();
    let n_heads = cfg.num_attention_heads().unwrap();
    let n_kv = cfg.num_key_value_heads().unwrap();
    let layers = cfg.num_hidden_layers().unwrap();
    let eps = cfg.rms_norm_eps();
    let theta = cfg.rope_theta();
    let head_dim = d / n_heads;
    let kv_dim = head_dim * n_kv;
    let reps = (n_heads / n_kv).max(1);
    let vocab = cfg.vocab_size().unwrap();

    let emb = weights.get("model.embed_tokens.weight").unwrap();
    let mut hidden = emb[token * d..(token + 1) * d].to_vec();

    for li in 0..layers {
        let in_g = weights
            .get(&format!("model.layers.{li}.input_layernorm.weight"))
            .unwrap();
        let post_g = weights
            .get(&format!("model.layers.{li}.post_attention_layernorm.weight"))
            .unwrap();
        let normed = rmsnorm(&hidden, eps, in_g);
        let mut q = matvec_fwht(
            weights
                .get(&format!("model.layers.{li}.self_attn.q_proj.weight"))
                .unwrap(),
            d,
            d,
            &normed,
        );
        let mut k = matvec_fwht(
            weights
                .get(&format!("model.layers.{li}.self_attn.k_proj.weight"))
                .unwrap(),
            kv_dim,
            d,
            &normed,
        );
        let v = matvec_fwht(
            weights
                .get(&format!("model.layers.{li}.self_attn.v_proj.weight"))
                .unwrap(),
            kv_dim,
            d,
            &normed,
        );
        apply_rope(&mut q, n_heads, head_dim, 0, theta);
        apply_rope(&mut k, n_kv, head_dim, 0, theta);

        let inv = 1.0f32 / (head_dim as f32).sqrt();
        let mut ctx = vec![0.0f32; d];
        for h in 0..n_heads {
            let q_hs = h * head_dim;
            let kv_h = h / reps;
            let kv_hs = kv_h * head_dim;
            let mut score = 0.0f32;
            for j in 0..head_dim {
                score += q[q_hs + j] * k[kv_hs + j];
            }
            let g = 1.0 / (1.0 + (-score * inv).exp());
            for j in 0..head_dim {
                ctx[q_hs + j] = g * v[kv_hs + j];
            }
        }
        let wo = matvec_fwht(
            weights
                .get(&format!("model.layers.{li}.self_attn.o_proj.weight"))
                .unwrap(),
            d,
            d,
            &ctx,
        );
        for i in 0..d {
            hidden[i] += wo[i];
        }

        let norm2 = rmsnorm(&hidden, eps, post_g);
        let gate = matvec_fwht(
            weights
                .get(&format!("model.layers.{li}.mlp.gate_proj.weight"))
                .unwrap(),
            ffn,
            d,
            &norm2,
        );
        let up = matvec_fwht(
            weights
                .get(&format!("model.layers.{li}.mlp.up_proj.weight"))
                .unwrap(),
            ffn,
            d,
            &norm2,
        );
        let mut sw = vec![0.0f32; ffn];
        for i in 0..ffn {
            sw[i] = silu(gate[i]) * up[i];
        }
        let down = matvec_fwht(
            weights
                .get(&format!("model.layers.{li}.mlp.down_proj.weight"))
                .unwrap(),
            d,
            ffn,
            &sw,
        );
        for i in 0..d {
            hidden[i] += down[i];
        }
    }

    let final_g = weights.get("model.norm.weight").unwrap();
    let normed = rmsnorm(&hidden, eps, final_g);
    let lm = weights
        .get("lm_head.weight")
        .or_else(|| weights.get("model.embed_tokens.weight"))
        .unwrap();
    matvec_fwht(lm, vocab, d, &normed)
}

#[test]
fn milestone13_hf_directory_e2e() {
    let sandbox = unique_dir("run");
    let fixture = sandbox.join("hf_fixture");
    let spec = MiniHfDonorSpec::default();
    let weights = write_mini_hf_donor_directory(&fixture, &spec).expect("write fixture");
    let donor_dir = resolve_donor_dir(&fixture);
    let using_fixture = donor_dir == fixture;

    let cfg = ResonanceConfig {
        vocab_size: 64,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        ffn_dim: 128,
        ste_steps: 2,
    };
    let mut engine =
        VortexResonanceEngine::bootstrap(cfg, None, &sandbox).expect("bootstrap");

    // Fidelity-only run: skip autonomous /synthesize side-quests during absorb.
    // SAFETY: test-local process env; not shared across parallel workers for this harness.
    std::env::set_var("VORTEX_AUTO_SYNTH_MAX", "0");
    assert_eq!(std::env::var("VORTEX_AUTO_SYNTH_MAX").unwrap(), "0");

    let t0 = Instant::now();
    let (_slot, report) = engine
        .absorb_safetensors_donor(&donor_dir)
        .expect("absorb HF directory");
    let absorb_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let donor = engine.donor_graph().expect("donor graph active");
    eprintln!(
        "[milestone13_hf_directory_e2e] dir={} layers={} eps={:.1e} rope_theta={} peak_ram={:.1}KB absorb={:.1}ms avg_jev_cos={:.6}",
        donor_dir.display(),
        donor.layers.len(),
        donor.rms_norm_eps,
        donor.rope_theta,
        report.max_peak_working_ram_bytes as f64 / 1024.0,
        absorb_ms,
        report.avg_jev_cosine_sim
    );

    assert!(report.max_peak_working_ram_bytes < 64 * 1024 * 1024);
    assert!(!donor.layers.is_empty());

    if using_fixture {
        assert!((donor.rms_norm_eps - 1e-6).abs() < 1e-9);
        assert!((donor.rope_theta - 100_000.0).abs() < 1.0);
        assert_eq!(donor.layers.len(), 2);
        assert_eq!(donor.final_norm_gamma.len(), 64);
        assert!((donor.final_norm_gamma[0] - 1.05).abs() < 0.05);
        assert!((donor.layers[0].input_layernorm_gamma[0] - 1.02).abs() < 0.05);

        let hf = HuggingFaceModelConfig::load(&fixture.join("config.json")).unwrap();
        let mut cos_acc = 0.0f32;
        let mut cos_n = 0usize;
        let mut best = 0.0f32;
        for token in [0u16, 1, 2, 3, 5, 7, 11, 17] {
            let ref_logits = bf16_reference_logits(&weights, &hf, token as usize);
            let donor_logits = engine
                .donor_forward_logits(&[token])
                .expect("donor forward");
            let vocab = donor.vocab_size.min(ref_logits.len()).min(donor_logits.len());
            let cos = cosine_sim(&ref_logits[..vocab], &donor_logits[..vocab]);
            best = best.max(cos);
            cos_acc += cos;
            cos_n += 1;
            eprintln!("  token={token} logits_cos={cos:.6}");
        }
        let mean_cos = cos_acc / cos_n.max(1) as f32;
        eprintln!(
            "[milestone13_hf_directory_e2e] mean logits cosine={mean_cos:.6} best={best:.6} (need > 0.995)"
        );
        assert!(
            mean_cos > 0.995,
            "expected mean end-to-end BF16 logits cosine > 0.995, got mean={mean_cos} best={best}"
        );

        let reply = engine.respond_with_telemetry("hello", 8).expect("generate");
        eprintln!(
            "[milestone13_hf_directory_e2e] sample reply conf={:.2} text={}",
            reply.epistemic_confidence,
            reply.text.chars().take(80).collect::<String>()
        );
    } else {
        eprintln!(
            "[milestone13_hf_directory_e2e] REAL donor: layers={} d={} ffn={} heads={}/{} vocab={} peak={:.1}MB",
            donor.layers.len(),
            donor.d_model,
            donor.ffn_dim,
            donor.n_heads,
            donor.n_kv_heads,
            donor.vocab_size,
            report.max_peak_working_ram_bytes as f64 / (1024.0 * 1024.0)
        );
        assert!(
            donor.layers.len() >= 2,
            "expected multi-layer real donor, got {}",
            donor.layers.len()
        );
        assert!(
            (donor.rope_theta - 100_000.0).abs() < 1.0,
            "SmolLM2 rope_theta should be 100000, got {}",
            donor.rope_theta
        );
        let reply = engine.respond_with_telemetry("hello", 12).expect("generate");
        eprintln!(
            "[milestone13_hf_directory_e2e] real-donor sample conf={:.2} text={}",
            reply.epistemic_confidence,
            reply.text.chars().take(120).collect::<String>()
        );
    }
}
