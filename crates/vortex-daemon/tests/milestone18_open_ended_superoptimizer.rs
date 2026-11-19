//! Milestone 18: open-ended RustKernelMutator + multi-gen `/mission` + live `.dylib` hot-swap.

use std::path::PathBuf;

use vortex_core::HotPathImplKind;
use vortex_daemon::{
    execute_repl_command, HotPathSlot, ResonanceConfig, VortexResonanceEngine,
};
use vortex_gate::{compile_kernel_cdylib, KernelMutationKind, RustKernelMutator};

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "vortex_m18_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    let _ = std::fs::create_dir_all(&p);
    p
}

#[test]
fn milestone18_open_ended_superoptimizer() {
    let sandbox = unique_dir("rsi");
    let snap = sandbox.join("genesis.vortex");

    let cfg = ResonanceConfig {
        vocab_size: 256,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        ffn_dim: 128,
        ste_steps: 1,
    };
    let mut engine = VortexResonanceEngine::bootstrap(cfg, None, &sandbox).expect("bootstrap");
    let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .expect("workspace root");
    engine.set_workspace_root(&workspace);

    // Epoch-0 calibration must never report 0.0 ns (release-safe).
    for (i, slot) in HotPathSlot::ALL.iter().enumerate() {
        let m = &engine.hotpath().metrics_snapshot()[i];
        assert!(
            m.measured_ns_per_op > 0.0,
            "{} Epoch0 measured_ns_per_op must be > 0, got {}",
            slot.as_str(),
            m.measured_ns_per_op
        );
        assert!(
            m.baseline_ns_per_op > 0.0,
            "{} Epoch0 baseline_ns_per_op must be > 0, got {}",
            slot.as_str(),
            m.baseline_ns_per_op
        );
    }

    // Unit: mutator + rustc cdylib compile for one optimizing chiral kernel.
    let kernel =
        RustKernelMutator::generate(HotPathSlot::ChiralDissonance, KernelMutationKind::DualAccumulatorILP);
    let epochs = sandbox.join("vortex_epochs");
    let artifact = compile_kernel_cdylib(&kernel, &epochs, 1).expect("cdylib compile");
    assert!(artifact.path.exists(), "dylib missing: {}", artifact.path.display());
    assert_eq!(artifact.blake3_hex.len(), 64);
    eprintln!(
        "[m18 dylib] {} blake3={}",
        artifact.path.display(),
        &artifact.blake3_hex[..16]
    );

    // Identical Gen0/Gen1/Gen2 protocol: median-of-5 live dispatch after warm-up.
    let ns_gen0 = engine.measure_hot_forward_proxy_ns(128);
    eprintln!("[m18 Gen0] hot-forward proxy (median-of-5)={ns_gen0:.1} ns");

    let goal =
        "Optimize hot-path ternary row quantizer and chiral dissonance via bitwise SWAR";

    // --- Gen 1 ---
    let g1 = engine.execute_autonomous_mission(goal).expect("gen1 mission");
    assert!(g1.phases_completed >= 4, "Gen1 must complete all 4 phases");
    assert!(g1.dream.is_some());
    let t1 = g1.tournament_log.join("\n");
    eprintln!("[m18 Gen1 TOURNAMENT]\n{t1}\n{}", g1.summary);
    assert!(
        t1.contains("Candidate A rejected by rustc") || t1.contains("-> DPO"),
        "Gen1 Candidate A -> DPO:\n{t1}"
    );
    assert!(t1.contains("Candidate B:"), "Gen1 Candidate B:\n{t1}");
    assert!(
        t1.contains("NEW CHAMPION") || t1.contains("[SLOT RETAINED]"),
        "Gen1 must promote or retain per-slot:\n{t1}"
    );
    assert!(
        !t1.contains("snapshot serialization"),
        "must not mislabel mission errors as snapshot serialization"
    );
    let dream1 = g1.dream.as_ref().unwrap();
    assert!(
        dream1.hyperedges_after >= dream1.hyperedges_before,
        "DCH must not shrink"
    );

    let ns_gen1 = engine.measure_hot_forward_proxy_ns(128);
    eprintln!(
        "[m18 Gen1] hot-forward (median-of-5)={ns_gen1:.1} ns (was {ns_gen0:.1}) speedup={:.2}x",
        ns_gen0 / ns_gen1.max(1e-9)
    );
    assert!(
        ns_gen1 <= ns_gen0 * 1.05,
        "Gen1 must not regress hot-forward badly: gen0={ns_gen0:.1} gen1={ns_gen1:.1}"
    );

    // At least one slot should be Swar or Dylib champion after Gen1 for this RSI goal.
    let q1 = engine.hotpath().active_impl(HotPathSlot::QuantizeRow);
    let c1 = engine.hotpath().active_impl(HotPathSlot::ChiralDissonance);
    assert!(
        matches!(
            q1,
            HotPathImplKind::SwarChampion | HotPathImplKind::DylibChampion
        ) || matches!(
            c1,
            HotPathImplKind::SwarChampion | HotPathImplKind::DylibChampion
        ),
        "expected at least one promoted slot, quantize={q1:?} chiral={c1:?}"
    );

    // --- Gen 2 ---
    let g2 = engine
        .execute_autonomous_mission(&format!("{goal} generation 2 unroll"))
        .expect("gen2 mission");
    assert!(g2.phases_completed >= 4, "Gen2 must complete all 4 phases");
    let t2 = g2.tournament_log.join("\n");
    eprintln!("[m18 Gen2 TOURNAMENT]\n{t2}\n{}", g2.summary);
    assert!(g2.dream.is_some());
    // Gen2 may RETAIN slots that already hold champions — still must finish dream.
    assert!(
        t2.contains("NEW CHAMPION")
            || t2.contains("[SLOT RETAINED]")
            || t2.contains("no slots promoted"),
        "Gen2 tournament must log promotion or retention:\n{t2}"
    );

    let ns_gen2 = engine.measure_hot_forward_proxy_ns(128);
    eprintln!(
        "[m18 Gen2] hot-forward (median-of-5)={ns_gen2:.1} ns | Gen0→Gen2 speedup={:.2}x",
        ns_gen0 / ns_gen2.max(1e-9)
    );
    assert!(
        ns_gen2 <= ns_gen0 * 1.05,
        "multi-gen RSI must not end slower than Gen0: gen0={ns_gen0:.1} gen2={ns_gen2:.1}"
    );

    let status = execute_repl_command(&mut engine, "/status", &snap)
        .unwrap()
        .unwrap();
    eprintln!("{status}");
    assert!(status.contains("Active Hot-Path Champions"));
    assert!(
        status.contains("SwarChampion")
            || status.contains("DylibChampion")
            || status.contains("dylib=")
    );
    // No zero baselines in status text for the three fast slots.
    for line in status.lines().filter(|l| {
        l.contains("TdotSliceFn") || l.contains("ChiralDissonanceFn") || l.contains("TopologyRouteFn")
    }) {
        assert!(
            !line.contains("| 0.0 ns/op |"),
            "release-safe status must not show 0.0 ns/op: {line}"
        );
    }

    let metrics = engine.hotpath().metrics_snapshot();
    let any_dylib = metrics.iter().any(|m| {
        m.impl_kind == HotPathImplKind::DylibChampion || m.dylib_path.is_some()
    });
    let any_swar = metrics
        .iter()
        .any(|m| m.impl_kind == HotPathImplKind::SwarChampion);
    assert!(
        any_dylib || any_swar,
        "HotPathDispatchTable must hold at least one non-baseline champion after Gen1/Gen2"
    );
    eprintln!(
        "[m18 CHAMPIONS]\n{}",
        engine.hotpath().status_lines().join("\n")
    );
}
