//! Milestone 14: DonorKvCache parity/speedup + autonomous vision modality organ.

use std::path::PathBuf;
use std::time::Instant;

use vortex_daemon::{
    execute_repl_command, DonorKvCache, ResonanceConfig, VortexResonanceEngine,
};
use vortex_foundry::{write_mini_hf_donor_directory, MiniHfDonorSpec};
use vortex_organ_vision::write_pgm_pattern;

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "vortex_m14_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    let _ = std::fs::create_dir_all(&p);
    p
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn milestone14_kv_cache_parity_and_speedup() {
    let sandbox = unique_dir("kv");
    let donor_dir = sandbox.join("donor");
    // Larger vocab exercises parallel lm_head (>4096) while staying cheap to absorb.
    let spec = MiniHfDonorSpec {
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 4,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        vocab_size: 8192,
        rms_norm_eps: 1e-6,
        rope_theta: 100_000.0,
        tie_word_embeddings: true,
    };
    write_mini_hf_donor_directory(&donor_dir, &spec).expect("write mini donor");

    let cfg = ResonanceConfig {
        vocab_size: 64,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        ffn_dim: 128,
        ste_steps: 1,
    };
    let mut engine = VortexResonanceEngine::bootstrap(cfg, None, &sandbox).expect("bootstrap");
    std::env::set_var("VORTEX_AUTO_SYNTH_MAX", "0");
    let (_slot, report) = engine
        .absorb_safetensors_donor(&donor_dir)
        .expect("absorb");
    assert!(report.max_peak_working_ram_bytes < 64 * 1024 * 1024);

    let prompt: Vec<u16> = (0..12u16).map(|i| i % 64).collect();
    let mut gen = prompt.clone();
    for i in 0..16u16 {
        gen.push(64 + (i % 50));
    }

    // Full recompute baseline (no cache).
    let full = engine
        .donor_forward_logits_cached(&gen, None)
        .expect("full causal");

    // Cached prefill + step-by-step decode must match full recompute.
    let mut cache = engine.new_donor_kv_cache(gen.len() + 8).expect("kv alloc");
    let cached_prefill = engine
        .donor_forward_logits_cached(&prompt, Some(&mut cache))
        .expect("cached prefill");
    assert_eq!(cache.len, prompt.len());

    let mut running = prompt.clone();
    let mut last_cached = cached_prefill;
    for &tok in &gen[prompt.len()..] {
        running.push(tok);
        last_cached = engine
            .donor_forward_logits_cached(&running, Some(&mut cache))
            .expect("cached step");
    }
    let diff = max_abs_diff(&full, &last_cached);
    eprintln!(
        "[m14_kv] logits max_abs_diff={diff:.3e} (need < 1e-5) vocab={}",
        full.len()
    );
    assert!(
        diff < 1e-5,
        "KV-cache logits must match full recompute, got max_abs_diff={diff}"
    );

    // Speedup: 16 decode steps with cache vs full recompute each step.
    let steps = 16usize;
    let mut seq = prompt.clone();
    let t_full0 = Instant::now();
    for s in 0..steps {
        seq.push((100 + s as u16) % 200);
        let _ = engine.donor_forward_logits_cached(&seq, None).expect("full step");
    }
    let full_ms = t_full0.elapsed().as_secs_f64() * 1000.0;

    let mut seq2 = prompt.clone();
    let mut cache2 = engine.new_donor_kv_cache(prompt.len() + steps + 4).unwrap();
    let _ = engine
        .donor_forward_logits_cached(&seq2, Some(&mut cache2))
        .unwrap();
    let t_c0 = Instant::now();
    for s in 0..steps {
        seq2.push((100 + s as u16) % 200);
        let _ = engine
            .donor_forward_logits_cached(&seq2, Some(&mut cache2))
            .expect("cached decode");
    }
    let cached_ms = t_c0.elapsed().as_secs_f64() * 1000.0;
    let speedup = full_ms / cached_ms.max(1e-9);
    eprintln!(
        "[m14_kv] 16-step full={full_ms:.1}ms cached_decode={cached_ms:.1}ms speedup={speedup:.2}x"
    );
    assert!(
        speedup >= 1.5,
        "expected >=1.5x decode speedup with DonorKvCache, got {speedup:.2}x (full={full_ms:.1}ms cached={cached_ms:.1}ms)"
    );

    // Parallel lm_head smoke: vocab 8192 > 4096.
    assert!(engine.donor_graph().unwrap().vocab_size > 4096);
    let _ = DonorKvCache::new(4, 32, 8);
}

#[test]
fn milestone14_vision_modality_organ_e2e() {
    let sandbox = unique_dir("vision");
    let cfg = ResonanceConfig {
        vocab_size: 256,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        ffn_dim: 128,
        ste_steps: 1,
    };
    let mut engine = VortexResonanceEngine::bootstrap(cfg, None, &sandbox).expect("bootstrap");
    assert!(!engine.vision_organ_active());

    let snap = sandbox.join("genesis.vortex");
    let evolve = execute_repl_command(&mut engine, "/evolve-vision", &snap)
        .expect("evolve-vision")
        .expect("some");
    eprintln!("{evolve}");
    assert!(engine.vision_organ_active());
    assert!(evolve.contains("10/10") || evolve.contains("/10"));

    let img = sandbox.join("cross.pgm");
    write_pgm_pattern(&img, "cross", 2).expect("pgm");
    let vision = execute_repl_command(
        &mut engine,
        &format!("/vision {}", img.display()),
        &snap,
    )
    .expect("vision")
    .expect("some");
    eprintln!("{vision}");
    assert!(vision.contains("визуальном") || vision.contains("visual"));
    assert!(engine.last_vision_label().is_some());

    let ask = execute_repl_command(
        &mut engine,
        "Что изображено на последнем визуальном паттерне?",
        &snap,
    )
    .expect("ask")
    .expect("some");
    eprintln!("{ask}");
    assert!(
        ask.to_lowercase().contains("cross")
            || ask.contains("plus")
            || ask.contains("паттерне")
            || ask.contains("visual"),
        "expected grounded vision reply, got: {ask}"
    );

    // Second geometry should update the last-pattern binding.
    let circ = sandbox.join("circle.pgm");
    write_pgm_pattern(&circ, "circle", 2).unwrap();
    let v2 = engine.ingest_vision_path(&circ).expect("circle");
    eprintln!("{v2}");
    assert!(engine.last_vision_label().unwrap().contains("circle") || v2.contains("circle") || v2.contains("blob") || v2.contains("figure") || v2.contains("паттерне"));
}
