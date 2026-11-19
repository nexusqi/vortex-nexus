use vortex_foundry::{
    StreamingModelCrystallizer, SyntheticCheckpointConfig, STREAMING_MAX_PEAK_RAM_BYTES,
};

#[test]
fn test_streaming_model_crystallizer_6layers_d384_zero_oom() {
    let tmp_ckpt = std::env::temp_dir().join(format!(
        "vortex_m6_synth_6x7_d384_{}.safetensors",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp_ckpt);

    let cfg = SyntheticCheckpointConfig {
        d_model: 384,
        num_layers: 6,
        use_bf16: true,
    };

    let crystallizer = StreamingModelCrystallizer::default();
    let (arena, report) = crystallizer
        .crystallize_checkpoint(&tmp_ckpt, true, &cfg)
        .expect("streaming crystallization succeeds");

    eprintln!("\n{}", report.format_telemetry_table());

    // 6 layers * 7 projections = 42 tensors
    assert_eq!(report.layers.len(), 42);
    assert_eq!(report.crystallized_hubs.len(), 42);
    assert!(
        report.max_peak_working_ram_bytes < STREAMING_MAX_PEAK_RAM_BYTES,
        "peak RAM {} exceeded 64 MB limit",
        report.max_peak_working_ram_bytes
    );

    // Compression ratios: BF16 -> TritPlane64 -> FractalCrystal
    assert!(report.total_trit_plane_bytes < report.total_source_bytes);
    assert!(report.total_fractal_bytes <= report.total_trit_plane_bytes);
    assert_eq!(arena.used_bytes(), report.total_trit_plane_bytes);

    // JEV (FWHT) significantly improves Cosine Similarity and reduces Reconstruction Error vs No-JEV
    assert!(
        report.avg_jev_cosine_sim > report.avg_no_jev_cosine_sim,
        "expected JEV cosine ({}) > No-JEV cosine ({})",
        report.avg_jev_cosine_sim,
        report.avg_no_jev_cosine_sim
    );
    assert!(
        report.avg_jev_rel_error < report.avg_no_jev_rel_error,
        "expected JEV rel error ({}) < No-JEV rel error ({})",
        report.avg_jev_rel_error,
        report.avg_no_jev_rel_error
    );

    let _ = std::fs::remove_file(&tmp_ckpt);
}
