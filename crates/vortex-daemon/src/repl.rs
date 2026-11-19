use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
// Path used by /vision-ask

use crate::error::DaemonError;
use crate::resonance::VortexResonanceEngine;

/// Executes a single Parent REPL command line against `engine` and returns a formatted output string.
/// Returns `Ok(None)` when `/quit` or `/exit` is requested.
pub fn execute_repl_command(
    engine: &mut VortexResonanceEngine,
    line: &str,
    default_snapshot_path: &Path,
) -> Result<Option<String>, DaemonError> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(Some(String::new()));
    }

    if trimmed == "/quit" || trimmed == "/exit" {
        return Ok(None);
    }

    if trimmed == "/status" {
        return Ok(Some(engine.status_report()));
    }

    if trimmed == "/save" || trimmed.starts_with("/save ") {
        let target_path = trimmed
            .strip_prefix("/save")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| default_snapshot_path.to_path_buf());
        let bytes_written = engine.save_crystal_snapshot(&target_path)?;
        let genesis_sidecar = target_path.with_extension("genesis.pub");
        return Ok(Some(format!(
            "[SAVE] Persisted verified crystal snapshot -> {} ({:.1} KB, Epoch {}) + {}",
            target_path.display(),
            bytes_written as f64 / 1024.0,
            engine.current_epoch_id(),
            genesis_sidecar.display()
        )));
    }

    if trimmed == "/evolve" {
        let prev_epoch = engine.current_epoch_id();
        let broken_candidate = r#"
pub fn evolve_perm_probe(lanes: Vec<i8>) -> usize {
    let moved = lanes;
    let _bad: &str = moved.len();
    lanes.len()
}
"#;
        let (slot, stages, diags) = engine.evolve_with_sparsity_permuter(Some(broken_candidate))?;
        return Ok(Some(format!(
            "[EVOLVE] RustcMentor caught {} error(s) -> NegativeDpoLog={} | DCH 5-step + {}/10 gate passed | SparsityColumnPermuter active | Epoch {} -> {} ({:?})",
            diags.len(),
            engine.negative_dpo_count(),
            stages,
            prev_epoch,
            engine.current_epoch_id(),
            slot
        )));
    }

    if trimmed == "/evolve-vision" {
        let prev_epoch = engine.current_epoch_id();
        let (slot, stages) = engine.acquire_vision_modality()?;
        return Ok(Some(format!(
            "[EVOLVE-VISION] VisionPatchOrgan acquired | RustcMentor+tests OK | DCH 5-step + {stages}/10 gate | Epoch {prev_epoch} -> {} ({slot:?})",
            engine.current_epoch_id()
        )));
    }

    if let Some(path_str) = trimmed.strip_prefix("/vision ") {
        let path = PathBuf::from(path_str.trim());
        let reply = engine.ingest_vision_path(&path)?;
        return Ok(Some(format!(
            "[VISION] {}\n[organ={} | last={}]",
            reply,
            engine.vision_organ_active(),
            engine.last_vision_label().unwrap_or("?")
        )));
    }

    if let Some(rest) = trimmed.strip_prefix("/vision-ask ") {
        let Some((img, question)) = rest.split_once('|') else {
            return Ok(Some(
                "[VISION-ASK] Syntax: /vision-ask <image_path> | <question_or_code_prompt>".into(),
            ));
        };
        let reply = engine.vision_ask(Path::new(img.trim()), question.trim())?;
        return Ok(Some(format!(
            "{}\n[VISION-ASK | chiral={:.3} | ppl={:.2} | conf={:.2} | visual={}]",
            reply.text,
            reply.chiral_dissonance,
            reply.perplexity,
            reply.epistemic_confidence,
            engine.last_vision_label().unwrap_or("?")
        )));
    }

    if trimmed == "/dream" {
        let report = engine.run_dream_consolidation_cycle()?;
        return Ok(Some(format!(
            "[DREAM] Fractal fold {} planes -> {} seeds ({} B -> {} B, lossless={}) | DCH hyperedges {} -> {} (DPO consumed={}) | RAM {} -> {} B",
            report.planes_scanned,
            report.patterns_folded,
            report.fractal_bytes_before,
            report.fractal_bytes_after,
            report.lossless,
            report.hyperedges_before,
            report.hyperedges_after,
            report.dpo_records_consumed,
            report.active_ram_bytes_before,
            report.active_ram_bytes_after
        )));
    }

    if let Some(goal) = trimmed.strip_prefix("/mission ") {
        let report = engine.execute_autonomous_mission(goal.trim())?;
        let tourney = if report.tournament_log.is_empty() {
            String::new()
        } else {
            format!(
                "\n[TOURNAMENT]\n{}",
                report.tournament_log.join("\n")
            )
        };
        let champs = if report.hotpath_champions_installed.is_empty() {
            String::new()
        } else {
            format!(
                "\n[HOTPATH] installed={} speedup={:.2}x",
                report.hotpath_champions_installed.join(","),
                report.hotpath_speedup
            )
        };
        return Ok(Some(format!(
            "[MISSION] {}\n[phases={} | skill={:?} stages={}/10 | forage={}/{} | chiral={:.3} | epoch {}->{}]{}{}",
            report.summary,
            report.phases_completed,
            report.skill_name,
            report.skill_stages,
            report.forage_files,
            report.forage_facts,
            report.chiral_dissonance,
            report.epoch_start,
            report.epoch_end,
            tourney,
            champs
        )));
    }

    if trimmed == "/forage-self" {
        let prev_epoch = engine.current_epoch_id();
        let (slot, report) = engine.forage_self_workspace()?;
        return Ok(Some(format!(
            "[FORAGE-SELF] Workspace self-ingestion: {} file(s) ({} B) -> EpitaxialAppend(+{} bits, {} facts) + {} semantic Hamming nodes + {}/10 gate | Epoch {} -> {} ({:?})",
            report.files_scanned,
            report.bytes_ingested,
            report.epitaxial_bits_added,
            report.extracted_facts,
            report.semantic_nodes_added,
            report.stages_passed,
            prev_epoch,
            report.new_epoch_id,
            slot
        )));
    }

    if let Some(path_str) = trimmed.strip_prefix("/forage ") {
        let forage_path = PathBuf::from(path_str.trim());
        let prev_epoch = engine.current_epoch_id();
        let (slot, report) = engine.forage_knowledge(&forage_path)?;
        return Ok(Some(format!(
            "[FORAGE] Ingested {} file(s) ({} B) -> EpitaxialAppend(+{} bits, {} facts) + {} semantic Hamming nodes + {}/10 gate | Epoch {} -> {} ({:?})",
            report.files_scanned,
            report.bytes_ingested,
            report.epitaxial_bits_added,
            report.extracted_facts,
            report.semantic_nodes_added,
            report.stages_passed,
            prev_epoch,
            report.new_epoch_id,
            slot
        )));
    }

    if let Some(path_str) = trimmed.strip_prefix("/absorb ") {
        let donor_path = PathBuf::from(path_str.trim());
        let prev_epoch = engine.current_epoch_id();
        let (slot, report) = engine.absorb_safetensors_donor(&donor_path)?;
        let donor_layers = engine
            .donor_graph()
            .map(|d| d.layers.len())
            .unwrap_or(0);
        return Ok(Some(format!(
            "[ABSORB] Streamed {} donor tensors -> {} transformer layer(s) ({:.1} KB src -> {:.1} KB Trit -> {:.1} KB Fractal | PeakRAM {:.1} KB < 64 MB) | Epoch {} -> {} ({:?})",
            report.layers.len(),
            donor_layers,
            report.total_source_bytes as f64 / 1024.0,
            report.total_trit_plane_bytes as f64 / 1024.0,
            report.total_fractal_bytes as f64 / 1024.0,
            report.max_peak_working_ram_bytes as f64 / 1024.0,
            prev_epoch,
            engine.current_epoch_id(),
            slot
        )));
    }

    if let Some(spec) = trimmed.strip_prefix("/synthesize ") {
        let prev_epoch = engine.current_epoch_id();
        let (slot, skill, stages) = engine.synthesize_skill(spec.trim())?;
        return Ok(Some(format!(
            "[SYNTHESIZE] Skill `{}` ({}) registered | RustcMentor+tests OK | DCH 5-step + {}/10 gate | hive banks={} facts={} | Epoch {} -> {} ({:?})",
            skill.name,
            skill.signature,
            stages,
            engine.hive_bank_count(),
            engine.hive_occupied_facts(),
            prev_epoch,
            engine.current_epoch_id(),
            slot
        )));
    }

    if let Some(rest) = trimmed.strip_prefix("/teach ") {
        let Some((trigger, response)) = rest.split_once("=>") else {
            return Ok(Some(
                "[TEACH] Syntax: /teach <trigger> => <response>".to_string(),
            ));
        };
        let trigger = trigger.trim();
        let response = response.trim();
        if trigger.is_empty() || response.is_empty() {
            return Ok(Some(
                "[TEACH] Both <trigger> and <response> must be non-empty".to_string(),
            ));
        }
        let prev_epoch = engine.current_epoch_id();
        let (slot, bits_added, assoc_slot) = engine.teach_epitaxial_pair(trigger, response)?;
        return Ok(Some(format!(
            "[TEACH] EpitaxialAppend (+{} bits in assoc slot #{}, 0.0% forgetting) | Epoch {} -> {} ({:?})",
            bits_added,
            assoc_slot,
            prev_epoch,
            engine.current_epoch_id(),
            slot
        )));
    }

    if let Some(trigger) = trimmed.strip_prefix("/forget ") {
        let trigger = trigger.trim();
        let prev_epoch = engine.current_epoch_id();
        let (slot, bits_excised, shunt) = engine.forget_epitaxial_pair(trigger)?;
        let shift = shunt.map(|s| s.gain_shift).unwrap_or(0);
        return Ok(Some(format!(
            "[FORGET] TopologicalExcise (-{} bits, homeostatic shunt shift={}) | Epoch {} -> {} ({:?})",
            bits_excised,
            shift,
            prev_epoch,
            engine.current_epoch_id(),
            slot
        )));
    }

    // Default: resonance generation with real-time telemetry
    let reply = engine.respond_with_telemetry(trimmed, 40)?;
    let mode_tag = if reply.auto_foraged_from.is_some() {
        "AUTO-FORAGED"
    } else if reply.matched_epitaxial_rule {
        "EPITAXIAL"
    } else if reply.fused_epitaxial_context {
        "EPITAXIAL+CRYSTAL"
    } else {
        "CRYSTAL"
    };
    Ok(Some(format!(
        "{}\n[Epoch {} | Active RAM {:.1} KB | ZSkip {:.1}% | {:.1} tok/s | conf {:.2} | {}]",
        reply.text,
        reply.epoch_id,
        reply.active_ram_kb,
        reply.zskip_pct,
        reply.tokens_per_sec,
        reply.epistemic_confidence,
        mode_tag
    )))
}

/// Runs the interactive Parent REPL reading commands from stdin until `/quit` or EOF.
pub fn run_interactive_repl(
    engine: &mut VortexResonanceEngine,
    default_snapshot_path: &Path,
) -> Result<(), DaemonError> {
    println!("=== VORTEX AUTOPOIETIC PARENT REPL ===");
    println!("Commands: <text> | /teach <trigger> => <response> | /forget <trigger> | /forage <path> | /forage-self | /absorb <dir_or_safetensors> | /synthesize <fn spec> | /evolve | /evolve-vision | /vision <image> | /vision-ask <image> | <q> | /dream | /mission <goal> | /save [path] | /status | /quit");
    println!("Resume later: cargo run --release -p vortex-daemon -- --repl --load genesis.vortex");
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        print!("vortex[e{}]> ", engine.current_epoch_id());
        let _ = stdout.flush();

        let mut line = String::new();
        let read_bytes = stdin.lock().read_line(&mut line).map_err(|e| {
            vortex_core::CoreError::Io(e)
        })?;
        if read_bytes == 0 {
            break;
        }
        match execute_repl_command(engine, &line, default_snapshot_path) {
            Ok(Some(out)) => {
                if !out.is_empty() {
                    println!("{out}");
                }
            }
            Ok(None) => break,
            Err(e) => eprintln!("[ERROR] {e}"),
        }
    }
    Ok(())
}

/// Runs a deterministic scripted verification of all REPL commands (used when launched without `--repl`).
pub fn run_scripted_repl_demo(
    engine: &mut VortexResonanceEngine,
    snapshot_path: &Path,
) -> Result<Vec<String>, DaemonError> {
    let commands = [
        "/status",
        "TritPlane64",
        "/teach who created vortex => NexusQI Parent Architecture (BLAKE3 anchored)",
        "/teach hardware target => Apple M3 8GB RAM Zero-Skip Ternary Runtime",
        "who created vortex",
        "hardware target",
        "/forget hardware target",
        "hardware target",
        "who created vortex",
        "/evolve",
        "/save",
        "/status",
    ];

    let mut transcript = Vec::with_capacity(commands.len());
    for cmd in commands {
        let out = execute_repl_command(engine, cmd, snapshot_path)?
            .unwrap_or_default();
        transcript.push(format!("> {cmd}\n{out}"));
    }
    Ok(transcript)
}
