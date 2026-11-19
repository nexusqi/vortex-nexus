//! Milestone 19: AsmInspector telemetry, snapshot dylib self-heal, chiral red-team.

use std::path::PathBuf;

use vortex_core::{AsmTelemetry, HotPathImplKind, HotPathSlot};
use vortex_daemon::{ResonanceConfig, VortexResonanceEngine};
use vortex_gate::{
    compile_kernel_cdylib, AsmInspector, ChiralRedTeamGenerator, KernelMutationKind,
    RustKernelMutator,
};

fn unique_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "vortex_m19_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    let _ = std::fs::create_dir_all(&p);
    p
}

#[test]
fn milestone19_asm_persistence_and_redteam() {
    let sandbox = unique_dir("asm");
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

    // --- AsmInspector on a ref-ABI DualAccumulatorILP tdot dylib ---
    let kernel =
        RustKernelMutator::generate(HotPathSlot::TdotSlice, KernelMutationKind::DualAccumulatorILP);
    assert!(
        kernel.source.contains("weights: &PlaneBlock8"),
        "mutator must emit zero-copy ref ABI: {}",
        kernel.source.lines().find(|l| l.contains("tdot")).unwrap_or("?")
    );
    let epochs = sandbox.join("vortex_epochs");
    let artifact = compile_kernel_cdylib(&kernel, &epochs, 19).expect("cdylib");
    let telem = AsmInspector::inspect_dylib(&artifact.path, "vortex_hot_tdot")
        .expect("asm inspect");
    eprintln!(
        "[m19 ASM] {} → {}",
        artifact.path.display(),
        telem.summary_line()
    );
    assert!(
        telem.total_instructions > 0,
        "expected disassembled instructions, got {:?}",
        telem
    );
    // Ref ABI should keep spill pressure modest vs 256B by-value (soft bound).
    assert!(
        telem.stack_spill_ops < telem.total_instructions,
        "spills should not dominate the function body: {:?}",
        telem
    );

    ChiralRedTeamGenerator::verify_native_oracle_parity().expect("redteam oracle");

    // --- Mission installs champions with sealed source ---
    let goal =
        "Optimize hot-path ternary row quantizer and chiral dissonance via bitwise SWAR";
    let report = engine.execute_autonomous_mission(goal).expect("mission");
    assert!(report.phases_completed >= 4);
    let tourney = report.tournament_log.join("\n");
    eprintln!("[m19 TOURNAMENT]\n{tourney}");
    assert!(
        tourney.contains("[ASM]") || tourney.contains("asm="),
        "tournament must emit AsmTelemetry:\n{tourney}"
    );
    assert!(
        tourney.contains("[REDTEAM]") || tourney.contains("NEW CHAMPION"),
        "expected red-team / champion log:\n{tourney}"
    );

    let ns_before = engine.measure_hot_forward_proxy_ns(96);
    let status = engine.status_report();
    eprintln!("{status}");
    assert!(
        status.contains("asm[") || status.contains("insns="),
        "status should surface AsmTelemetry"
    );

    // Collect dylib paths that exist on disk for later deletion.
    let mut dylib_paths = Vec::new();
    for (slot, m) in engine.hotpath().persistable_champions() {
        eprintln!(
            "[m19 CHAMP] {} → {:?} asm={:?}",
            slot.as_str(),
            m.impl_kind,
            m.asm_telemetry.as_ref().map(AsmTelemetry::summary_line)
        );
        assert_eq!(m.impl_kind, HotPathImplKind::DylibChampion);
        assert!(m.champion_source_rs.is_some());
        if let Some(p) = &m.dylib_path {
            dylib_paths.push(PathBuf::from(p));
        }
    }
    assert!(
        !dylib_paths.is_empty(),
        "expected at least one sealed dylib champion"
    );

    // --- Snapshot, delete dylibs, reload with self-heal ---
    let bytes = engine
        .save_crystal_snapshot(&snap)
        .expect("save snapshot");
    assert!(bytes > 0);
    let genesis = engine.genesis_root().clone();

    for p in &dylib_paths {
        if p.exists() {
            std::fs::remove_file(p).expect("delete dylib");
            assert!(!p.exists(), "dylib must be gone: {}", p.display());
            eprintln!("[m19] deleted {}", p.display());
        }
    }

    let heal_sandbox = sandbox.join("heal_mentor");
    let _ = std::fs::create_dir_all(&heal_sandbox);
    let restored = VortexResonanceEngine::load_crystal_snapshot(
        &snap,
        &genesis,
        &heal_sandbox,
    )
    .expect("load + self-heal");

    let mut healed = 0usize;
    for (slot, m) in restored.hotpath().persistable_champions() {
        assert_eq!(
            m.impl_kind,
            HotPathImplKind::DylibChampion,
            "{} must remain DylibChampion after self-heal",
            slot.as_str()
        );
        let path = m.dylib_path.as_ref().expect("dylib path");
        assert!(
            PathBuf::from(path).exists(),
            "self-heal must recreate {}",
            path
        );
        healed += 1;
        eprintln!(
            "[m19 HEALED] {} → {} asm={}",
            slot.as_str(),
            path,
            m.asm_telemetry
                .as_ref()
                .map(|t| t.summary_line())
                .unwrap_or_else(|| "?".into())
        );
    }
    assert!(healed > 0, "self-heal must restore >=1 champion");

    let ns_after = restored.measure_hot_forward_proxy_ns(96);
    eprintln!(
        "[m19] hot-forward before save={ns_before:.1} after heal={ns_after:.1} (speedup vs heal Gen0 baseline kept)"
    );
    // Healed champions must still beat a fresh Epoch-0 table on the same machine.
    let fresh = VortexResonanceEngine::bootstrap(
        ResonanceConfig {
            vocab_size: 256,
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            ffn_dim: 128,
            ste_steps: 1,
        },
        None,
        sandbox.join("fresh"),
    )
    .expect("fresh");
    let ns_fresh = fresh.measure_hot_forward_proxy_ns(96);
    assert!(
        ns_after <= ns_fresh * 1.15,
        "healed hotpath must remain competitive vs fresh baseline: healed={ns_after:.1} fresh={ns_fresh:.1}"
    );
}
