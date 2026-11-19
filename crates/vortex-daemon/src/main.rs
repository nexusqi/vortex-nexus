#![forbid(unsafe_code)]

use std::path::PathBuf;

use vortex_core::{genesis_pub_sidecar_path, load_genesis_pub};
use vortex_daemon::{
    run_interactive_repl, run_scripted_repl_demo, ResonanceConfig, VortexResonanceEngine,
};
use vortex_foundry::CorpusTrainerConfig;

fn resolve_workspace_root() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.join("crates").is_dir() {
        cwd
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .map(PathBuf::from)
            .unwrap_or(cwd)
    }
}

fn parse_load_path(args: &[String]) -> Option<PathBuf> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--load" {
            return args.get(i + 1).map(PathBuf::from);
        }
        if let Some(rest) = args[i].strip_prefix("--load=") {
            return Some(PathBuf::from(rest));
        }
        i += 1;
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let interactive_repl = args.iter().any(|a| a == "--repl");
    let train_corpus = args.iter().any(|a| a == "--train-corpus");
    let load_path = parse_load_path(&args);
    let snapshot_path = std::env::var_os("VORTEX_SNAPSHOT_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("genesis.vortex"));
    let sandbox_dir = std::env::temp_dir().join("vortex_daemon_repl_mentor");
    let workspace_root = resolve_workspace_root();

    let mut engine = if let Some(ref snap) = load_path {
        let genesis_path = genesis_pub_sidecar_path(snap);
        let genesis = load_genesis_pub(&genesis_path).unwrap_or_else(|e| {
            eprintln!(
                "[LOAD] Failed to read GenesisRoot sidecar {} ({e}). Run /save once to create it.",
                genesis_path.display()
            );
            std::process::exit(1);
        });
        let eng = VortexResonanceEngine::load_crystal_snapshot(snap, &genesis, &sandbox_dir)
            .unwrap_or_else(|e| {
                eprintln!("[LOAD] Failed to mmap/verify {}: {e}", snap.display());
                std::process::exit(1);
            });
        println!(
            "[LOAD] Resumed verified crystal {} + {} -> Epoch {} (DPO rejected={})",
            snap.display(),
            genesis_path.display(),
            eng.current_epoch_id(),
            eng.negative_dpo_count()
        );
        eng
    } else if interactive_repl || train_corpus {
        let (eng, art) = VortexResonanceEngine::bootstrap_from_corpus(
            &workspace_root,
            &sandbox_dir,
            CorpusTrainerConfig::default(),
        )
        .expect("corpus bootstrap failed");
        println!(
            "[BOOT] Subword BPE crystallized ({} B / {} tokens, vocab={}) from {} .rs files | CE {:.3} -> {:.3} (PPL {:.1} -> {:.1})",
            art.corpus_bytes_len,
            art.corpus_tokens_len,
            art.vocab_size,
            art.source_files_count,
            art.initial_ce_loss,
            art.crystallized_ce_loss,
            art.initial_perplexity,
            art.crystallized_perplexity
        );
        eng
    } else {
        VortexResonanceEngine::bootstrap(ResonanceConfig::default(), None, &sandbox_dir)
            .expect("bootstrap failed")
    };

    if interactive_repl {
        if let Err(e) = run_interactive_repl(&mut engine, &snapshot_path) {
            eprintln!("REPL exited with error: {e}");
            std::process::exit(1);
        }
    } else {
        let demo_snapshot = std::env::temp_dir().join(format!("genesis_demo_{}.vortex", std::process::id()));
        match run_scripted_repl_demo(&mut engine, &demo_snapshot) {
            Ok(lines) => {
                for block in lines {
                    println!("{block}\n");
                }
                let reloaded = VortexResonanceEngine::load_crystal_snapshot(
                    &demo_snapshot,
                    engine.genesis_root(),
                    &sandbox_dir,
                )
                .expect("verified mmap reload");
                println!(
                    "[RELOAD] mmap verified {} -> Epoch {} ({} rejected DPO entries preserved)",
                    demo_snapshot.display(),
                    reloaded.current_epoch_id(),
                    reloaded.negative_dpo_count()
                );
            }
            Err(e) => {
                eprintln!("Demo failed: {e}");
                std::process::exit(1);
            }
        }
        let _ = std::fs::remove_file(&demo_snapshot);
        let _ = std::fs::remove_file(genesis_pub_sidecar_path(&demo_snapshot));
    }

    let _ = std::fs::remove_dir_all(&sandbox_dir);
}
