//! Open-ended combinatorial kernel mutator for true RSI tournaments.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use vortex_core::HotPathSlot;

/// Algorithmic / adversarial mutation families explored by the Darwinian tournament.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum KernelMutationKind {
    /// Dual independent accumulators to hide Apple M3 pipeline latency.
    DualAccumulatorILP,
    /// Loop unroll factor over TritPlane64 streams.
    LoopUnroll2,
    LoopUnroll4,
    /// Branchless bit-mask selects / popcount style reductions.
    BranchlessSelect,
    /// Intentionally broken: wrong return type (feeds NegativeDpoLog).
    FlawedTypeError,
    /// Intentionally broken: borrow checker conflict (feeds NegativeDpoLog).
    FlawedBorrow,
}

impl KernelMutationKind {
    pub fn as_str(self) -> &'static str {
        match self {
            KernelMutationKind::DualAccumulatorILP => "DualAccumulatorILP",
            KernelMutationKind::LoopUnroll2 => "LoopUnroll2",
            KernelMutationKind::LoopUnroll4 => "LoopUnroll4",
            KernelMutationKind::BranchlessSelect => "BranchlessSelect",
            KernelMutationKind::FlawedTypeError => "FlawedTypeError",
            KernelMutationKind::FlawedBorrow => "FlawedBorrow",
        }
    }

    pub fn is_flawed(self) -> bool {
        matches!(
            self,
            KernelMutationKind::FlawedTypeError | KernelMutationKind::FlawedBorrow
        )
    }

    pub const OPTIMIZING: [KernelMutationKind; 4] = [
        KernelMutationKind::DualAccumulatorILP,
        KernelMutationKind::LoopUnroll2,
        KernelMutationKind::LoopUnroll4,
        KernelMutationKind::BranchlessSelect,
    ];
}

/// One generated candidate kernel ready for mentor / cdylib compile.
#[derive(Clone, Debug)]
pub struct MutatedKernel {
    pub kind: KernelMutationKind,
    pub slot: HotPathSlot,
    pub module_name: String,
    pub source: String,
    pub export_symbol: String,
}

/// Combinatorial generator of `#![forbid(unsafe_code)]` hot-path kernel sources.
pub struct RustKernelMutator;

impl RustKernelMutator {
    /// Full K-pool for one slot: flawed drafts + optimizing transforms.
    pub fn tournament_pool(slot: HotPathSlot) -> Vec<MutatedKernel> {
        let mut out = Vec::with_capacity(6);
        out.push(Self::generate(slot, KernelMutationKind::FlawedTypeError));
        out.push(Self::generate(slot, KernelMutationKind::FlawedBorrow));
        for kind in KernelMutationKind::OPTIMIZING {
            out.push(Self::generate(slot, kind));
        }
        out
    }

    pub fn generate(slot: HotPathSlot, kind: KernelMutationKind) -> MutatedKernel {
        let tag = format!(
            "{}_{}",
            slot.as_str().to_ascii_lowercase(),
            kind.as_str().to_ascii_lowercase()
        );
        let module_name = format!("vortex_mut_{tag}");
        let export_symbol = match slot {
            HotPathSlot::QuantizeRow => "vortex_hot_quantize",
            HotPathSlot::TdotSlice => "vortex_hot_tdot",
            HotPathSlot::ChiralDissonance => "vortex_hot_chiral",
            HotPathSlot::TopologyRoute => "vortex_hot_topology",
        };
        let source = match (slot, kind) {
            (_, KernelMutationKind::FlawedTypeError) => flawed_type_source(export_symbol),
            (_, KernelMutationKind::FlawedBorrow) => flawed_borrow_source(export_symbol),
            (HotPathSlot::TopologyRoute, k) => topology_source(k),
            (HotPathSlot::ChiralDissonance, k) => chiral_source(k),
            (HotPathSlot::TdotSlice, k) => tdot_source(k),
            (HotPathSlot::QuantizeRow, k) => quantize_source(k),
        };
        MutatedKernel {
            kind,
            slot,
            module_name,
            source,
            export_symbol: export_symbol.into(),
        }
    }
}

fn abi_preamble() -> &'static str {
    r#"
#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlaneBlock8 {
    pub nz: [u64; 8],
    pub sign: [u64; 8],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct F32Block64 {
    pub v: [f32; 64],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct QuantizeOut64 {
    pub trits: [i8; 64],
    pub scale: f32,
}
"#
}

fn flawed_type_source(export: &str) -> String {
    format!(
        r#"{pre}
pub fn {export}_broken() -> u32 {{
    let _ = "{export}";
    "not_a_u32"
}}
"#,
        pre = abi_preamble(),
        export = export
    )
}

fn flawed_borrow_source(export: &str) -> String {
    format!(
        r#"{pre}
pub fn {export}_broken_borrow() -> u32 {{
    let mut x = 1u32;
    let r1 = &mut x;
    let r2 = &mut x;
    *r1 + *r2
}}
"#,
        pre = abi_preamble(),
        export = export
    )
}

fn topology_source(kind: KernelMutationKind) -> String {
    let body = match kind {
        KernelMutationKind::BranchlessSelect => {
            // Branchless XOR via masks.
            "((x as u16) ^ (y as u16)) as u8"
        }
        KernelMutationKind::DualAccumulatorILP => {
            "let a = x; let b = y; (a ^ b).wrapping_add(0).wrapping_sub(0)"
        }
        KernelMutationKind::LoopUnroll2 | KernelMutationKind::LoopUnroll4 => "x ^ y",
        _ => "x ^ y",
    };
    format!(
        r#"{pre}
pub fn vortex_hot_topology(x: u8, y: u8) -> u8 {{
    {body}
}}
"#,
        pre = abi_preamble(),
        body = body
    )
}

fn chiral_source(kind: KernelMutationKind) -> String {
    let loop_body = match kind {
        KernelMutationKind::DualAccumulatorILP => r#"
    let mut disagree0 = 0u64;
    let mut disagree1 = 0u64;
    let mut active0 = 0u64;
    let mut active1 = 0u64;
    let mut i = 0usize;
    let n = (n as usize).min(8);
    while i + 1 < n {
        let a0 = (thesis.nz[i], thesis.sign[i]);
        let b0 = (anti.nz[i], anti.sign[i]);
        let a1 = (thesis.nz[i + 1], thesis.sign[i + 1]);
        let b1 = (anti.nz[i + 1], anti.sign[i + 1]);
        let support0 = a0.0 | b0.0;
        let support1 = a1.0 | b1.0;
        active0 += support0.count_ones() as u64;
        active1 += support1.count_ones() as u64;
        let topo0 = a0.0 ^ b0.0;
        let topo1 = a1.0 ^ b1.0;
        let pol0 = (a0.1 ^ b0.1) & (a0.0 & b0.0);
        let pol1 = (a1.1 ^ b1.1) & (a1.0 & b1.0);
        disagree0 += (topo0 | pol0).count_ones() as u64;
        disagree1 += (topo1 | pol1).count_ones() as u64;
        i += 2;
    }
    while i < n {
        let a = (thesis.nz[i], thesis.sign[i]);
        let b = (anti.nz[i], anti.sign[i]);
        let support = a.0 | b.0;
        active0 += support.count_ones() as u64;
        let topo = a.0 ^ b.0;
        let pol = (a.1 ^ b.1) & (a.0 & b.0);
        disagree0 += (topo | pol).count_ones() as u64;
        i += 1;
    }
    let disagree = disagree0 + disagree1;
    let active = active0 + active1;
"#,
        KernelMutationKind::LoopUnroll4 => r#"
    let mut disagree = 0u64;
    let mut active = 0u64;
    let n = (n as usize).min(8);
    let mut i = 0usize;
    while i + 3 < n {
        for k in 0..4 {
            let a = (thesis.nz[i + k], thesis.sign[i + k]);
            let b = (anti.nz[i + k], anti.sign[i + k]);
            let support = a.0 | b.0;
            active += support.count_ones() as u64;
            let topo = a.0 ^ b.0;
            let pol = (a.1 ^ b.1) & (a.0 & b.0);
            disagree += (topo | pol).count_ones() as u64;
        }
        i += 4;
    }
    while i < n {
        let a = (thesis.nz[i], thesis.sign[i]);
        let b = (anti.nz[i], anti.sign[i]);
        let support = a.0 | b.0;
        active += support.count_ones() as u64;
        let topo = a.0 ^ b.0;
        let pol = (a.1 ^ b.1) & (a.0 & b.0);
        disagree += (topo | pol).count_ones() as u64;
        i += 1;
    }
"#,
        KernelMutationKind::LoopUnroll2 | KernelMutationKind::BranchlessSelect => r#"
    let mut disagree = 0u64;
    let mut active = 0u64;
    let n = (n as usize).min(8);
    let mut i = 0usize;
    while i + 1 < n {
        for k in 0..2 {
            let a = (thesis.nz[i + k], thesis.sign[i + k]);
            let b = (anti.nz[i + k], anti.sign[i + k]);
            let support = a.0 | b.0;
            active += support.count_ones() as u64;
            let topo = a.0 ^ b.0;
            let pol = (a.1 ^ b.1) & (a.0 & b.0);
            disagree += (topo | pol).count_ones() as u64;
        }
        i += 2;
    }
    while i < n {
        let a = (thesis.nz[i], thesis.sign[i]);
        let b = (anti.nz[i], anti.sign[i]);
        let support = a.0 | b.0;
        active += support.count_ones() as u64;
        let topo = a.0 ^ b.0;
        let pol = (a.1 ^ b.1) & (a.0 & b.0);
        disagree += (topo | pol).count_ones() as u64;
        i += 1;
    }
"#,
        _ => unreachable!(),
    };
    // Zero-copy ref ABI: `&PlaneBlock8` → x0/x1 registers (AAPCS64), not 256B by-value spill.
    format!(
        r#"{pre}
pub fn vortex_hot_chiral(thesis: &PlaneBlock8, anti: &PlaneBlock8, n: u32) -> f32 {{
{loop_body}
    if active == 0 {{ 0.0 }} else {{ (disagree as f32) / (active as f32) }}
}}
"#,
        pre = abi_preamble(),
        loop_body = loop_body
    )
}

fn tdot_source(kind: KernelMutationKind) -> String {
    let body = match kind {
        KernelMutationKind::DualAccumulatorILP => r#"
    let mut acc0: i32 = 0;
    let mut acc1: i32 = 0;
    let n = (n as usize).min(8);
    let mut i = 0usize;
    while i + 1 < n {
        let w0 = (weights.nz[i], weights.sign[i]);
        let s0 = (states.nz[i], states.sign[i]);
        let w1 = (weights.nz[i + 1], weights.sign[i + 1]);
        let s1 = (states.nz[i + 1], states.sign[i + 1]);
        let both0 = w0.0 & s0.0;
        let both1 = w1.0 & s1.0;
        let same0 = !(w0.1 ^ s0.1);
        let same1 = !(w1.1 ^ s1.1);
        acc0 += (both0 & same0).count_ones() as i32;
        acc0 -= (both0 & !same0).count_ones() as i32;
        acc1 += (both1 & same1).count_ones() as i32;
        acc1 -= (both1 & !same1).count_ones() as i32;
        i += 2;
    }
    while i < n {
        let w = (weights.nz[i], weights.sign[i]);
        let s = (states.nz[i], states.sign[i]);
        let both = w.0 & s.0;
        let same = !(w.1 ^ s.1);
        acc0 += (both & same).count_ones() as i32;
        acc0 -= (both & !same).count_ones() as i32;
        i += 1;
    }
    acc0 + acc1
"#,
        KernelMutationKind::LoopUnroll4 => r#"
    let mut total: i32 = 0;
    let n = (n as usize).min(8);
    let mut i = 0usize;
    while i + 3 < n {
        for k in 0..4 {
            let w = (weights.nz[i + k], weights.sign[i + k]);
            let s = (states.nz[i + k], states.sign[i + k]);
            let both = w.0 & s.0;
            let same = !(w.1 ^ s.1);
            total += (both & same).count_ones() as i32;
            total -= (both & !same).count_ones() as i32;
        }
        i += 4;
    }
    while i < n {
        let w = (weights.nz[i], weights.sign[i]);
        let s = (states.nz[i], states.sign[i]);
        let both = w.0 & s.0;
        let same = !(w.1 ^ s.1);
        total += (both & same).count_ones() as i32;
        total -= (both & !same).count_ones() as i32;
        i += 1;
    }
    total
"#,
        _ => r#"
    let mut total: i32 = 0;
    let n = (n as usize).min(8);
    for i in 0..n {
        let w = (weights.nz[i], weights.sign[i]);
        let s = (states.nz[i], states.sign[i]);
        let both = w.0 & s.0;
        let same = !(w.1 ^ s.1);
        total += (both & same).count_ones() as i32;
        total -= (both & !same).count_ones() as i32;
    }
    total
"#,
    };
    format!(
        r#"{pre}
pub fn vortex_hot_tdot(weights: &PlaneBlock8, states: &PlaneBlock8, n: u32) -> i32 {{
{body}
}}
"#,
        pre = abi_preamble(),
        body = body
    )
}

fn quantize_source(kind: KernelMutationKind) -> String {
    let select = match kind {
        KernelMutationKind::BranchlessSelect => r#"
        let pos = (val > best_tau) as i8;
        let neg = (val < -best_tau) as i8;
        out.trits[i] = pos - neg;
"#,
        _ => r#"
        if val > best_tau { out.trits[i] = 1; }
        else if val < -best_tau { out.trits[i] = -1; }
        else { out.trits[i] = 0; }
"#,
    };
    format!(
        r#"{pre}
pub fn vortex_hot_quantize(w: &F32Block64) -> QuantizeOut64 {{
    let mut abs_buf = [0.0f32; 64];
    let mut n_abs = 0usize;
    for i in 0..64 {{
        let a = w.v[i].abs();
        if a > 1e-9 {{
            abs_buf[n_abs] = a;
            n_abs += 1;
        }}
    }}
    let mut out = QuantizeOut64 {{ trits: [0; 64], scale: 0.0 }};
    if n_abs == 0 {{
        return out;
    }}
    // insertion sort (tiny n)
    for i in 1..n_abs {{
        let mut j = i;
        while j > 0 && abs_buf[j] < abs_buf[j - 1] {{
            abs_buf.swap(j, j - 1);
            j -= 1;
        }}
    }}
    let mut best_score = -1.0f64;
    let mut best_tau = 0.0f32;
    let mut best_scale = 0.0f32;
    let step = (n_abs / 48).max(1);
    let mut idx = 0usize;
    while idx < n_abs {{
        let tau = abs_buf[idx] * 0.999;
        let mut dot = 0.0f64;
        let mut nnz = 0usize;
        for i in 0..64 {{
            let val = w.v[i];
            if val > tau {{ dot += val as f64; nnz += 1; }}
            else if val < -tau {{ dot -= val as f64; nnz += 1; }}
        }}
        if nnz > 0 {{
            let score = (dot * dot) / (nnz as f64);
            if score > best_score {{
                best_score = score;
                best_tau = tau;
                best_scale = (dot / (nnz as f64)) as f32;
            }}
        }}
        idx += step;
    }}
    out.scale = best_scale;
    for i in 0..64 {{
        let val = w.v[i];
        {select}
    }}
    out
}}
"#,
        pre = abi_preamble(),
        select = select
    )
}

/// Result of compiling a mutated kernel to a native cdylib.
#[derive(Clone, Debug)]
pub struct CompiledDylibArtifact {
    pub path: PathBuf,
    pub blake3_hex: String,
    pub module_name: String,
    pub export_symbol: String,
    pub kind: KernelMutationKind,
    pub slot: HotPathSlot,
    /// Full source that was fed to `rustc` (algo + FFI shim) — used for snapshot self-heal.
    pub champion_source_rs: String,
    pub source_blake3_hex: String,
    pub asm_telemetry: crate::asm_inspector::AsmTelemetry,
}

/// Compile `kernel` with `rustc --crate-type cdylib -O` into `epochs_dir/slot_*_e{epoch}.dylib`.
pub fn compile_kernel_cdylib(
    kernel: &MutatedKernel,
    epochs_dir: &Path,
    epoch: u16,
) -> Result<CompiledDylibArtifact, String> {
    if kernel.kind.is_flawed() {
        return Err("refusing to compile flawed mutation to dylib".into());
    }
    fs::create_dir_all(epochs_dir).map_err(|e| e.to_string())?;
    let src_path = epochs_dir.join(format!("{}_e{epoch}.rs", kernel.module_name));
    let export = &kernel.export_symbol;
    let algo = kernel
        .source
        .replace("pub fn vortex_hot_quantize", "pub fn algo_quantize")
        .replace("pub fn vortex_hot_tdot", "pub fn algo_tdot")
        .replace("pub fn vortex_hot_chiral", "pub fn algo_chiral")
        .replace("pub fn vortex_hot_topology", "pub fn algo_topology");
    // Ref ABI shim: large blocks by `&T` so args land in x0/x1 (AAPCS64), not stack spills.
    let shim = match kernel.slot {
        HotPathSlot::QuantizeRow => format!(
            "#[no_mangle]\npub extern \"C\" fn {export}(w: &F32Block64) -> QuantizeOut64 {{ algo_quantize(w) }}\n"
        ),
        HotPathSlot::TdotSlice => format!(
            "#[no_mangle]\npub extern \"C\" fn {export}(weights: &PlaneBlock8, states: &PlaneBlock8, n: u32) -> i32 {{ algo_tdot(weights, states, n) }}\n"
        ),
        HotPathSlot::ChiralDissonance => format!(
            "#[no_mangle]\npub extern \"C\" fn {export}(thesis: &PlaneBlock8, anti: &PlaneBlock8, n: u32) -> f32 {{ algo_chiral(thesis, anti, n) }}\n"
        ),
        HotPathSlot::TopologyRoute => format!(
            "#[no_mangle]\npub extern \"C\" fn {export}(x: u8, y: u8) -> u8 {{ algo_topology(x, y) }}\n"
        ),
    };
    let wrapped = format!(
        "// Vortex RSI cdylib: safe algorithm + zero-copy ref ABI FFI shim\n{algo}\n{shim}\n"
    );
    fs::write(&src_path, &wrapped).map_err(|e| e.to_string())?;
    let source_blake3_hex = blake3::hash(wrapped.as_bytes()).to_hex().to_string();

    let dll_suffix = std::env::consts::DLL_SUFFIX;
    let out_name = format!(
        "slot_{}_e{}{}",
        kernel.slot.as_str().to_ascii_lowercase(),
        epoch,
        dll_suffix
    );
    let out_path = epochs_dir.join(out_name);

    let status = Command::new("rustc")
        .arg("--crate-type")
        .arg("cdylib")
        .arg("-O")
        .arg("-C")
        .arg("opt-level=3")
        .arg("-o")
        .arg(&out_path)
        .arg(&src_path)
        .status()
        .map_err(|e| format!("rustc spawn: {e}"))?;
    if !status.success() {
        return Err(format!(
            "rustc cdylib failed for {} (status={status})",
            kernel.module_name
        ));
    }
    let bytes = fs::read(&out_path).map_err(|e| e.to_string())?;
    let blake3_hex = blake3::hash(&bytes).to_hex().to_string();
    let asm_telemetry = crate::asm_inspector::AsmInspector::inspect_dylib(
        &out_path,
        &kernel.export_symbol,
    )
    .unwrap_or_default();
    Ok(CompiledDylibArtifact {
        path: out_path,
        blake3_hex,
        module_name: kernel.module_name.clone(),
        export_symbol: kernel.export_symbol.clone(),
        kind: kernel.kind,
        slot: kernel.slot,
        champion_source_rs: wrapped,
        source_blake3_hex,
        asm_telemetry,
    })
}

/// Recompile a previously sealed champion source (snapshot self-heal).
pub fn recompile_champion_source(
    source_rs: &str,
    slot: HotPathSlot,
    epochs_dir: &Path,
    epoch: u16,
) -> Result<CompiledDylibArtifact, String> {
    fs::create_dir_all(epochs_dir).map_err(|e| e.to_string())?;
    let export = match slot {
        HotPathSlot::QuantizeRow => "vortex_hot_quantize",
        HotPathSlot::TdotSlice => "vortex_hot_tdot",
        HotPathSlot::ChiralDissonance => "vortex_hot_chiral",
        HotPathSlot::TopologyRoute => "vortex_hot_topology",
    };
    let src_path = epochs_dir.join(format!("heal_{}_{epoch}.rs", slot.as_str().to_ascii_lowercase()));
    fs::write(&src_path, source_rs).map_err(|e| e.to_string())?;
    let source_blake3_hex = blake3::hash(source_rs.as_bytes()).to_hex().to_string();
    let dll_suffix = std::env::consts::DLL_SUFFIX;
    let out_path = epochs_dir.join(format!(
        "slot_{}_e{}{}",
        slot.as_str().to_ascii_lowercase(),
        epoch,
        dll_suffix
    ));
    let status = Command::new("rustc")
        .arg("--crate-type")
        .arg("cdylib")
        .arg("-O")
        .arg("-C")
        .arg("opt-level=3")
        .arg("-o")
        .arg(&out_path)
        .arg(&src_path)
        .status()
        .map_err(|e| format!("rustc heal spawn: {e}"))?;
    if !status.success() {
        return Err(format!("self-heal rustc failed for {} ({status})", slot.as_str()));
    }
    let bytes = fs::read(&out_path).map_err(|e| e.to_string())?;
    let blake3_hex = blake3::hash(&bytes).to_hex().to_string();
    let asm_telemetry =
        crate::asm_inspector::AsmInspector::inspect_dylib(&out_path, export).unwrap_or_default();
    Ok(CompiledDylibArtifact {
        path: out_path,
        blake3_hex,
        module_name: format!("heal_{}", slot.as_str()),
        export_symbol: export.into(),
        kind: KernelMutationKind::DualAccumulatorILP,
        slot,
        champion_source_rs: source_rs.to_string(),
        source_blake3_hex,
        asm_telemetry,
    })
}

/// Among already-compiled artifacts, pick the one with minimal ARM64 stack-spill pressure.
pub fn select_lowest_spill_artifact(
    artifacts: &[CompiledDylibArtifact],
) -> Option<&CompiledDylibArtifact> {
    artifacts.iter().min_by_key(|a| a.asm_telemetry.spill_pressure_score())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_contains_flawed_and_optimizing() {
        let pool = RustKernelMutator::tournament_pool(HotPathSlot::ChiralDissonance);
        assert!(pool.iter().any(|k| k.kind.is_flawed()));
        assert!(pool
            .iter()
            .any(|k| k.kind == KernelMutationKind::DualAccumulatorILP));
        assert!(pool.iter().any(|k| k.source.contains("vortex_hot_chiral")));
    }
}
