//! Milestone 17: Evolutionary tournament + live HotPathDispatchTable RSI hot-swap.

use std::path::PathBuf;

use vortex_core::HotPathImplKind;
use vortex_daemon::{
    execute_repl_command, HotPathSlot, ResonanceConfig, VortexResonanceEngine,
};

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "vortex_m17_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    let _ = std::fs::create_dir_all(&p);
    p
}

#[test]
fn milestone17_true_rsi_hotswap() {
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

    // --- Pre-mission baseline ---
    let pre_status = engine.status_report();
    assert!(
        pre_status.contains("Active Hot-Path Champions"),
        "status must list hot-path champions table:\n{pre_status}"
    );
    assert!(
        pre_status.contains("QuantizeRowFn") && pre_status.contains("epoch0_baseline"),
        "Epoch-0 baselines must occupy slots:\n{pre_status}"
    );
    let ns_before = engine.measure_hot_forward_proxy_ns(96);
    let q_before = engine.hotpath().active_impl(HotPathSlot::QuantizeRow);
    let c_before = engine.hotpath().active_impl(HotPathSlot::ChiralDissonance);
    assert_eq!(q_before, HotPathImplKind::Baseline);
    assert_eq!(c_before, HotPathImplKind::Baseline);
    let dpo_before = engine.negative_dpo_count();
    eprintln!(
        "[m17 PRE] hot-forward proxy={ns_before:.1} ns | quantize={q_before:?} | chiral={c_before:?} | dpo={dpo_before}"
    );

    // --- /mission with Darwinian tournament ---
    let goal =
        "Optimize hot-path ternary row quantizer and chiral dissonance via bitwise SWAR";
    let report = engine
        .execute_autonomous_mission(goal)
        .expect("rsi mission");
    let tourney = report.tournament_log.join("\n");
    eprintln!("[m17 TOURNAMENT]\n{tourney}\n{}", report.summary);

    assert!(report.phases_completed >= 4);
    assert!(!report.tournament_log.is_empty());
    assert!(!report.hotpath_champions_installed.is_empty());
    assert!(report.hotpath_speedup >= 1.0);
    assert!(
        tourney.contains("Candidate A rejected by rustc")
            || tourney.contains("rejected by rustc -> DPO"),
        "tournament must reject Candidate A into DPO:\n{tourney}"
    );
    assert!(
        tourney.contains("Candidate B:") && tourney.contains("ns"),
        "tournament must report Candidate B latency:\n{tourney}"
    );
    assert!(
        tourney.contains("Candidate C:") && tourney.contains("NEW CHAMPION"),
        "tournament must crown Candidate C:\n{tourney}"
    );

    // Phase-4 dream inside mission must fold Candidate A into DCH (+≥1 edge).
    let dream = report.dream.as_ref().expect("mission dream");
    eprintln!(
        "[m17 DREAM] DCH {} -> {} | DPO consumed={} | fractal {} -> {} B",
        dream.hyperedges_before,
        dream.hyperedges_after,
        dream.dpo_records_consumed,
        dream.fractal_bytes_before,
        dream.fractal_bytes_after
    );
    assert!(
        dream.hyperedges_after > dream.hyperedges_before,
        "DCH must grow +1 edge from Candidate A DPO during /dream"
    );
    assert!(
        dream.dpo_records_consumed >= 1 || engine.negative_dpo_count() > dpo_before,
        "Candidate A failure must feed NegativeDpoLog"
    );

    // --- Post-mission: at least one RSI slot flipped + overall faster ---
    let q_after = engine.hotpath().active_impl(HotPathSlot::QuantizeRow);
    let c_after = engine.hotpath().active_impl(HotPathSlot::ChiralDissonance);
    let t_after = engine.hotpath().active_impl(HotPathSlot::TdotSlice);
    let is_promoted = |k: HotPathImplKind| {
        matches!(
            k,
            HotPathImplKind::SwarChampion | HotPathImplKind::DylibChampion
        )
    };
    assert!(
        is_promoted(q_after) || is_promoted(c_after) || is_promoted(t_after),
        "at least one hot-path slot must be SWAR/dylib champion (q={q_after:?} c={c_after:?} t={t_after:?})"
    );

    let ns_after = engine.measure_hot_forward_proxy_ns(96);
    eprintln!(
        "[m17 POST] hot-forward proxy={ns_after:.1} ns (was {ns_before:.1}) | speedup={:.2}x",
        ns_before / ns_after.max(1e-9)
    );
    assert!(
        ns_after < ns_before,
        "live hot-path after mission must be faster: before={ns_before:.1} after={ns_after:.1}"
    );

    // --- /status champions table ---
    let status = execute_repl_command(&mut engine, "/status", &snap)
        .unwrap()
        .unwrap();
    eprintln!("{status}");
    assert!(status.contains("Active Hot-Path Champions"));
    assert!(
        status.contains("SwarChampion")
            || status.contains("DylibChampion")
            || status.contains("swar_champion")
            || status.contains("dylib=")
    );
    assert!(status.contains("QuantizeRowFn") && status.contains("ChiralDissonanceFn"));

    let metrics = engine.hotpath().metrics_snapshot();
    let any_promoted = metrics.iter().any(|m| {
        matches!(
            m.impl_kind,
            HotPathImplKind::SwarChampion | HotPathImplKind::DylibChampion
        )
    });
    assert!(any_promoted, "expected a promoted hot-path champion");
    eprintln!(
        "[m17 CHAMPIONS]\n{}",
        engine.hotpath().status_lines().join("\n")
    );
}
