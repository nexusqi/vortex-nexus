//! ARM64 assembly introspection for compiled RSI `.dylib` champions.

use std::path::Path;
use std::process::Command;

pub use vortex_core::AsmTelemetry;

/// Disassembles a native cdylib and scores one exported symbol.
pub struct AsmInspector;

impl AsmInspector {
    /// Inspect `symbol_name` (e.g. `vortex_hot_tdot`) inside `dylib_path`.
    pub fn inspect_dylib(
        dylib_path: &Path,
        symbol_name: &str,
    ) -> Result<AsmTelemetry, String> {
        if !dylib_path.exists() {
            return Err(format!("dylib missing: {}", dylib_path.display()));
        }
        let listing = disassemble(dylib_path)?;
        let body = extract_symbol_body(&listing, symbol_name)
            .ok_or_else(|| format!("symbol `{symbol_name}` not found in disassembly"))?;
        Ok(score_arm64_body(&body))
    }
}

fn disassemble(dylib_path: &Path) -> Result<String, String> {
    // Prefer macOS otool; fall back to llvm/gnu objdump.
    let otool = Command::new("otool")
        .arg("-tvV")
        .arg(dylib_path)
        .output();
    if let Ok(out) = otool {
        if out.status.success() {
            return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
        }
    }
    for bin in ["objdump", "llvm-objdump", "gobjdump"] {
        let out = Command::new(bin)
            .arg("-d")
            .arg(dylib_path)
            .output()
            .map_err(|e| format!("{bin}: {e}"))?;
        if out.status.success() {
            return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
        }
    }
    Err("neither otool nor objdump could disassemble dylib".into())
}

fn extract_symbol_body(listing: &str, symbol_name: &str) -> Option<String> {
    // Mach-O: `_vortex_hot_tdot:` ; ELF/objdump: `<vortex_hot_tdot>:` or `vortex_hot_tdot:`
    let markers = [
        format!("_{symbol_name}:"),
        format!("<{symbol_name}>:"),
        format!("{symbol_name}:"),
        format!("_{symbol_name} "),
    ];
    let lines: Vec<&str> = listing.lines().collect();
    let mut start = None;
    for (i, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if markers.iter().any(|m| trimmed.contains(m.as_str()) || trimmed.starts_with(m.as_str()))
            && (trimmed.contains(symbol_name))
        {
            // Prefer exact label lines.
            if trimmed.ends_with(':') || trimmed.contains(">:") {
                start = Some(i + 1);
                break;
            }
            if start.is_none() {
                start = Some(i + 1);
            }
        }
    }
    let start = start?;
    let mut body = String::new();
    for line in lines.iter().skip(start) {
        let t = line.trim();
        // Next global symbol / section boundary.
        if (t.ends_with(':') && !t.contains('\t') && !t.contains("  "))
            || t.starts_with("(__TEXT")
            || t.starts_with("Disassembly of")
        {
            // Allow local labels like `LBB0_1:`.
            if t.starts_with('_') && t.ends_with(':') && !t.starts_with("LBB") && !t.starts_with("L_")
            {
                break;
            }
            if t.starts_with('<') && t.ends_with(">:") {
                break;
            }
        }
        body.push_str(line);
        body.push('\n');
        if body.len() > 64_000 {
            break;
        }
    }
    if body.trim().is_empty() {
        None
    } else {
        Some(body)
    }
}

fn score_arm64_body(body: &str) -> AsmTelemetry {
    let mut telem = AsmTelemetry::default();
    for line in body.lines() {
        let lower = line.to_ascii_lowercase();
        // Skip pure labels / addresses without mnemonic.
        let insn = match extract_mnemonic(&lower) {
            Some(m) => m,
            None => continue,
        };
        telem.total_instructions += 1;

        if insn == "cnt"
            || insn == "uaddlv"
            || insn == "addv"
            || insn == "eor"
            || insn == "eon"
            || insn == "bic"
            || insn.starts_with("cnt.")
            || insn.starts_with("uaddlv.")
        {
            telem.vector_popcnt_ops += 1;
        }

        if insn.starts_with("b.")
            || insn == "b"
            || insn == "bl"
            || insn == "br"
            || insn == "cbz"
            || insn == "cbnz"
            || insn == "tbz"
            || insn == "tbnz"
        {
            telem.branch_ops += 1;
        }

        // Stack spill: any memory operand mentioning sp.
        if lower.contains("[sp") || lower.contains("[ sp") {
            telem.stack_spill_ops += 1;
        }
    }
    telem
}

fn extract_mnemonic(line: &str) -> Option<String> {
    // otool: `0000000000003fa0	stp	x29, x30, [sp, #-0x10]!`
    // objdump: `   3fa0:       a9bf7bfd        stp     x29, x30, [sp, #-16]!`
    let tab = line.split('\t').collect::<Vec<_>>();
    if tab.len() >= 2 {
        let cand = tab[1].trim().split_whitespace().next()?.to_string();
        if looks_like_mnemonic(&cand) {
            return Some(cand);
        }
    }
    // Fallback: after hex address blob.
    let parts: Vec<&str> = line.split_whitespace().collect();
    for (i, p) in parts.iter().enumerate() {
        if looks_like_mnemonic(p) && i + 1 < parts.len() {
            // Prefer token after address-like field.
            if parts[0].chars().all(|c| c.is_ascii_hexdigit()) || parts[0].contains(':') {
                return Some((*p).to_string());
            }
        }
    }
    None
}

fn looks_like_mnemonic(s: &str) -> bool {
    let s = s.trim_end_matches(',');
    if s.is_empty() || s.len() > 12 {
        return false;
    }
    let first = s.chars().next().unwrap_or(' ');
    first.is_ascii_alphabetic()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_synthetic_arm64_listing() {
        let body = r#"
0000000000000000	stp	x29, x30, [sp, #-0x20]!
0000000000000004	eor	x0, x1, x2
0000000000000008	cnt	v0.8b, v1.8b
000000000000000c	cbz	x0, 0x20
0000000000000010	ldr	x3, [sp, #0x10]
0000000000000014	ret
"#;
        let t = score_arm64_body(body);
        assert!(t.total_instructions >= 5);
        assert!(t.vector_popcnt_ops >= 2); // eor + cnt
        assert!(t.branch_ops >= 1);
        assert!(t.stack_spill_ops >= 2);
    }
}
