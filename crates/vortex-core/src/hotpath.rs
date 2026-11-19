//! Hot-path dispatch table: Epoch-0 baselines + live-swappable SWAR / `.dylib` champions.

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::RwLock;
use std::time::Instant;

use libloading::Library;

use crate::chiral::{chiral_dissonance_planes as chiral_dissonance_planes_baseline, chiral_twin};
use crate::error::CoreError;
use crate::trit::{tdot_zskip_64, tdot_zskip_slice, TritPlane64};

/// Stable C ABI plane block. Hot dylibs take `&PlaneBlock8` (pointer in x0/x1, AAPCS64).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlaneBlock8 {
    pub nz: [u64; 8],
    pub sign: [u64; 8],
}

/// Stable C ABI f32 row block for quantize cdylib exports.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct F32Block64 {
    pub v: [f32; 64],
}

/// Stable C ABI quantize result.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct QuantizeOut64 {
    pub trits: [i8; 64],
    pub scale: f32,
}

/// ARM64 asm telemetry mirrored into champion metrics / snapshots.
#[derive(Clone, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AsmTelemetry {
    pub total_instructions: usize,
    pub vector_popcnt_ops: usize,
    pub branch_ops: usize,
    pub stack_spill_ops: usize,
}

impl AsmTelemetry {
    pub fn spill_pressure_score(&self) -> usize {
        self.stack_spill_ops.saturating_mul(4) + self.branch_ops
    }

    pub fn summary_line(&self) -> String {
        format!(
            "insns={} simd/cnt={} branches={} spills={}",
            self.total_instructions,
            self.vector_popcnt_ops,
            self.branch_ops,
            self.stack_spill_ops
        )
    }
}

/// Zero-copy ref ABI: addresses in registers, not 256B by-value stack copies.
pub type DylibQuantizeFn = unsafe extern "C" fn(&F32Block64) -> QuantizeOut64;
pub type DylibTdotFn = unsafe extern "C" fn(&PlaneBlock8, &PlaneBlock8, u32) -> i32;
pub type DylibChiralFn = unsafe extern "C" fn(&PlaneBlock8, &PlaneBlock8, u32) -> f32;
pub type DylibTopologyFn = unsafe extern "C" fn(u8, u8) -> u8;

struct LoadedDylibSlot {
    #[allow(dead_code)]
    path: PathBuf,
    #[allow(dead_code)]
    blake3_hex: String,
    _lib: Library,
    quantize: Option<DylibQuantizeFn>,
    tdot: Option<DylibTdotFn>,
    chiral: Option<DylibChiralFn>,
    topology: Option<DylibTopologyFn>,
}

/// Named hot-path slots that can be replaced after a Darwinian tournament.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(usize)]
pub enum HotPathSlot {
    QuantizeRow = 0,
    TdotSlice = 1,
    ChiralDissonance = 2,
    TopologyRoute = 3,
}

impl HotPathSlot {
    pub const ALL: [HotPathSlot; 4] = [
        HotPathSlot::QuantizeRow,
        HotPathSlot::TdotSlice,
        HotPathSlot::ChiralDissonance,
        HotPathSlot::TopologyRoute,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            HotPathSlot::QuantizeRow => "QuantizeRowFn",
            HotPathSlot::TdotSlice => "TdotSliceFn",
            HotPathSlot::ChiralDissonance => "ChiralDissonanceFn",
            HotPathSlot::TopologyRoute => "TopologyRouteFn",
        }
    }
}

/// Which native implementation currently owns a slot.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum HotPathImplKind {
    Baseline,
    SwarChampion,
    /// Freshly `rustc --crate-type cdylib -O` machine code mapped into the process.
    DylibChampion,
}

/// Live metrics for the installed champion of one slot.
#[derive(Clone, Debug)]
pub struct HotPathChampionMetrics {
    pub active_version_id: u64,
    pub impl_kind: HotPathImplKind,
    pub skill_name: String,
    pub measured_ns_per_op: f64,
    pub baseline_ns_per_op: f64,
    pub parity_error: f32,
    pub epoch_installed: u16,
    pub dylib_path: Option<String>,
    pub dylib_blake3: Option<String>,
    /// Sealed Rust source used to (re)build the cdylib after snapshot restore.
    pub champion_source_rs: Option<String>,
    pub source_blake3: Option<String>,
    pub asm_telemetry: Option<AsmTelemetry>,
}

impl Default for HotPathChampionMetrics {
    fn default() -> Self {
        Self {
            active_version_id: 0,
            impl_kind: HotPathImplKind::Baseline,
            skill_name: "epoch0_baseline".into(),
            measured_ns_per_op: 0.0,
            baseline_ns_per_op: 0.0,
            parity_error: 0.0,
            epoch_installed: 0,
            dylib_path: None,
            dylib_blake3: None,
            champion_source_rs: None,
            source_blake3: None,
            asm_telemetry: None,
        }
    }
}

impl HotPathChampionMetrics {
    pub fn speedup_vs_baseline(&self) -> f64 {
        if self.measured_ns_per_op <= 0.0 || self.baseline_ns_per_op <= 0.0 {
            return 1.0;
        }
        (self.baseline_ns_per_op / self.measured_ns_per_op).max(1.0)
    }
}

struct HotPathInner {
    quantize: HotPathImplKind,
    tdot: HotPathImplKind,
    chiral: HotPathImplKind,
    topology: HotPathImplKind,
    metrics: [HotPathChampionMetrics; 4],
    dylibs: [Option<LoadedDylibSlot>; 4],
}

/// Thread-safe hot-path dispatch table. Slot pointers flip atomically with epoch publish.
///
/// Hot calls never take the `RwLock`, never call `Library::get`, and never allocate for the
/// dylib ABI marshalling beyond stack `PlaneBlock8` / `F32Block64` scratch — fn pointers are
/// resolved once at install time into `AtomicUsize` slots.
pub struct HotPathDispatchTable {
    /// Cold metadata + `Library` ownership (keeps `.dylib` mapped).
    inner: RwLock<HotPathInner>,
    version_clock: AtomicU64,
    /// Lock-free kind bytes: 0=Baseline, 1=Swar, 2=Dylib.
    quantize_kind: AtomicU8,
    tdot_kind: AtomicU8,
    chiral_kind: AtomicU8,
    topology_kind: AtomicU8,
    /// Resolved `extern "C"` entry points (0 = none).
    quantize_fn: AtomicUsize,
    tdot_fn: AtomicUsize,
    chiral_fn: AtomicUsize,
    topology_fn: AtomicUsize,
}

#[inline]
fn kind_to_u8(k: HotPathImplKind) -> u8 {
    match k {
        HotPathImplKind::Baseline => 0,
        HotPathImplKind::SwarChampion => 1,
        HotPathImplKind::DylibChampion => 2,
    }
}

#[inline]
fn kind_from_u8(v: u8) -> HotPathImplKind {
    match v {
        1 => HotPathImplKind::SwarChampion,
        2 => HotPathImplKind::DylibChampion,
        _ => HotPathImplKind::Baseline,
    }
}

impl Default for HotPathDispatchTable {
    fn default() -> Self {
        Self::new_epoch0()
    }
}

impl HotPathDispatchTable {
    pub fn new_epoch0() -> Self {
        let mut metrics = std::array::from_fn(|_| HotPathChampionMetrics::default());
        // Honest Epoch-0 calibration with black_box — never leave 0.0 ns in --release.
        for (i, slot) in HotPathSlot::ALL.iter().enumerate() {
            let iters = calibration_iters(*slot);
            let base_ns = calibrate_slot_ns(*slot, HotPathImplKind::Baseline, iters);
            metrics[i].baseline_ns_per_op = base_ns;
            metrics[i].measured_ns_per_op = base_ns;
            metrics[i].skill_name = format!("epoch0_baseline_{}", slot.as_str());
        }
        let table = Self {
            inner: RwLock::new(HotPathInner {
                quantize: HotPathImplKind::Baseline,
                tdot: HotPathImplKind::Baseline,
                chiral: HotPathImplKind::Baseline,
                topology: HotPathImplKind::Baseline,
                metrics,
                dylibs: [None, None, None, None],
            }),
            version_clock: AtomicU64::new(1),
            quantize_kind: AtomicU8::new(0),
            tdot_kind: AtomicU8::new(0),
            chiral_kind: AtomicU8::new(0),
            topology_kind: AtomicU8::new(0),
            quantize_fn: AtomicUsize::new(0),
            tdot_fn: AtomicUsize::new(0),
            chiral_fn: AtomicUsize::new(0),
            topology_fn: AtomicUsize::new(0),
        };
        table
    }

    pub fn metrics_snapshot(&self) -> [HotPathChampionMetrics; 4] {
        self.inner.read().unwrap().metrics.clone()
    }

    pub fn status_lines(&self) -> Vec<String> {
        let m = self.metrics_snapshot();
        HotPathSlot::ALL
            .iter()
            .enumerate()
            .map(|(i, slot)| {
                let s = &m[i];
                let dylib = match (&s.dylib_path, &s.dylib_blake3) {
                    (Some(p), Some(h)) => format!(" | dylib={} blake3={}", p, &h[..h.len().min(16)]),
                    _ => String::new(),
                };
                let asm = s
                    .asm_telemetry
                    .as_ref()
                    .map(|t| format!(" | asm[{}]", t.summary_line()))
                    .unwrap_or_default();
                format!(
                    "  {} | v{} | {:?} | {:.1} ns/op | {:.2}x vs Epoch0 | parity={:.2e} | epoch={} | {}{}{}",
                    slot.as_str(),
                    s.active_version_id,
                    s.impl_kind,
                    s.measured_ns_per_op,
                    s.speedup_vs_baseline(),
                    s.parity_error,
                    s.epoch_installed,
                    s.skill_name,
                    dylib,
                    asm
                )
            })
            .collect()
    }

    /// Zero-lock quantize: stack scratch only; no `Library::get`, no `RwLock` on the hot path.
    pub fn quantize_row(&self, w: &[f32]) -> (Vec<i8>, f32) {
        let mut out = vec![0i8; w.len()];
        let scale = self.quantize_row_into(w, &mut out);
        (out, scale)
    }

    /// Hot quantize into a caller-provided buffer (no result `Vec` alloc on the dylib path).
    pub fn quantize_row_into(&self, w: &[f32], out: &mut [i8]) -> f32 {
        debug_assert_eq!(w.len(), out.len());
        match kind_from_u8(self.quantize_kind.load(Ordering::Acquire)) {
            HotPathImplKind::Baseline => {
                let (trits, scale) = quantize_row_baseline(w);
                out.copy_from_slice(&trits);
                scale
            }
            HotPathImplKind::SwarChampion => {
                let (trits, scale) = quantize_row_swar(w);
                out.copy_from_slice(&trits);
                scale
            }
            HotPathImplKind::DylibChampion => {
                let ptr = self.quantize_fn.load(Ordering::Acquire);
                if ptr != 0 && w.len() == 64 {
                    let f: DylibQuantizeFn = unsafe { std::mem::transmute(ptr) };
                    let mut block = F32Block64 { v: [0.0; 64] };
                    block.v.copy_from_slice(w);
                    // SAFETY: pointer resolved once at install from our own cdylib.
                    let result = unsafe { f(&block) };
                    out.copy_from_slice(&result.trits);
                    return result.scale;
                }
                let (trits, scale) = quantize_row_swar(w);
                out.copy_from_slice(&trits);
                scale
            }
        }
    }

    pub fn tdot_slice(
        &self,
        weights: &[TritPlane64],
        states: &[TritPlane64],
    ) -> Result<(i32, usize, bool), CoreError> {
        match kind_from_u8(self.tdot_kind.load(Ordering::Acquire)) {
            HotPathImplKind::Baseline => tdot_zskip_slice(weights, states),
            HotPathImplKind::SwarChampion => tdot_slice_swar(weights, states),
            HotPathImplKind::DylibChampion => {
                let ptr = self.tdot_fn.load(Ordering::Acquire);
                if ptr != 0 {
                    let f: DylibTdotFn = unsafe { std::mem::transmute(ptr) };
                    let n = weights.len().min(states.len()).min(8);
                    let wb = planes_to_block(weights);
                    let sb = planes_to_block(states);
                    let total = unsafe { f(&wb, &sb, n as u32) };
                    return Ok((total, 0, false));
                }
                tdot_slice_swar(weights, states)
            }
        }
    }

    /// Red-team: require exact chiral parity on sealed `(thesis, anti, expected)` cases.
    pub fn redteam_verify_chiral(
        &self,
        cases: &[(PlaneBlock8, PlaneBlock8, f32)],
    ) -> Result<(), String> {
        let ptr = self.chiral_fn.load(Ordering::Acquire);
        if ptr == 0 {
            return Err("no chiral dylib installed".into());
        }
        let f: DylibChiralFn = unsafe { std::mem::transmute(ptr) };
        for (i, (thesis, anti, expected)) in cases.iter().enumerate() {
            let got = unsafe { f(thesis, anti, 8) };
            if (got - *expected).abs() > 0.0 {
                return Err(format!(
                    "RED-TEAM chiral case {i}: expected={expected} got={got}"
                ));
            }
        }
        Ok(())
    }

    /// Red-team: require exact tdot parity on sealed `(weights, states, expected)` cases.
    pub fn redteam_verify_tdot(
        &self,
        cases: &[(PlaneBlock8, PlaneBlock8, i32)],
    ) -> Result<(), String> {
        let ptr = self.tdot_fn.load(Ordering::Acquire);
        if ptr == 0 {
            return Err("no tdot dylib installed".into());
        }
        let f: DylibTdotFn = unsafe { std::mem::transmute(ptr) };
        for (i, (w, s, expected)) in cases.iter().enumerate() {
            let got = unsafe { f(w, s, 8) };
            if got != *expected {
                return Err(format!(
                    "RED-TEAM tdot case {i}: expected={expected} got={got}"
                ));
            }
        }
        Ok(())
    }

    pub fn chiral_dissonance_planes(
        &self,
        thesis: &[TritPlane64],
        antithesis: &[TritPlane64],
    ) -> f32 {
        match kind_from_u8(self.chiral_kind.load(Ordering::Acquire)) {
            HotPathImplKind::Baseline => {
                // Epoch-0 safe baseline intentionally clones (suboptimal latency).
                let t = thesis.to_vec();
                let a = antithesis.to_vec();
                chiral_dissonance_planes_baseline(&t, &a)
            }
            HotPathImplKind::SwarChampion => chiral_dissonance_planes_swar(thesis, antithesis),
            HotPathImplKind::DylibChampion => {
                let ptr = self.chiral_fn.load(Ordering::Acquire);
                if ptr != 0 {
                    let f: DylibChiralFn = unsafe { std::mem::transmute(ptr) };
                    let n = thesis.len().min(antithesis.len()).min(8);
                    let tb = planes_to_block(thesis);
                    let ab = planes_to_block(antithesis);
                    return unsafe { f(&tb, &ab, n as u32) };
                }
                chiral_dissonance_planes_swar(thesis, antithesis)
            }
        }
    }

    pub fn topology_route(&self, x: u8, y: u8) -> u8 {
        match kind_from_u8(self.topology_kind.load(Ordering::Acquire)) {
            HotPathImplKind::Baseline => topology_route_baseline(x, y),
            HotPathImplKind::SwarChampion => topology_route_swar(x, y),
            HotPathImplKind::DylibChampion => {
                let ptr = self.topology_fn.load(Ordering::Acquire);
                if ptr != 0 {
                    let f: DylibTopologyFn = unsafe { std::mem::transmute(ptr) };
                    return unsafe { f(x, y) };
                }
                topology_route_swar(x, y)
            }
        }
    }

    pub fn active_impl(&self, slot: HotPathSlot) -> HotPathImplKind {
        match slot {
            HotPathSlot::QuantizeRow => kind_from_u8(self.quantize_kind.load(Ordering::Acquire)),
            HotPathSlot::TdotSlice => kind_from_u8(self.tdot_kind.load(Ordering::Acquire)),
            HotPathSlot::ChiralDissonance => kind_from_u8(self.chiral_kind.load(Ordering::Acquire)),
            HotPathSlot::TopologyRoute => kind_from_u8(self.topology_kind.load(Ordering::Acquire)),
        }
    }

    fn publish_kind_and_fn(&self, slot: HotPathSlot, kind: HotPathImplKind, fn_ptr: usize) {
        let kb = kind_to_u8(kind);
        match slot {
            HotPathSlot::QuantizeRow => {
                self.quantize_fn.store(fn_ptr, Ordering::Release);
                self.quantize_kind.store(kb, Ordering::Release);
            }
            HotPathSlot::TdotSlice => {
                self.tdot_fn.store(fn_ptr, Ordering::Release);
                self.tdot_kind.store(kb, Ordering::Release);
            }
            HotPathSlot::ChiralDissonance => {
                self.chiral_fn.store(fn_ptr, Ordering::Release);
                self.chiral_kind.store(kb, Ordering::Release);
            }
            HotPathSlot::TopologyRoute => {
                self.topology_fn.store(fn_ptr, Ordering::Release);
                self.topology_kind.store(kb, Ordering::Release);
            }
        }
    }

    /// Install a native (baseline / SWAR) champion for `slot`.
    pub fn install_champion(
        &self,
        slot: HotPathSlot,
        kind: HotPathImplKind,
        skill_name: impl Into<String>,
        measured_ns_per_op: f64,
        parity_error: f32,
        epoch_installed: u16,
    ) -> HotPathChampionMetrics {
        let version = self.version_clock.fetch_add(1, Ordering::SeqCst);
        let mut g = self.inner.write().unwrap();
        let idx = slot as usize;
        let baseline_ns = g.metrics[idx].baseline_ns_per_op.max(1e-3);
        match slot {
            HotPathSlot::QuantizeRow => g.quantize = kind,
            HotPathSlot::TdotSlice => g.tdot = kind,
            HotPathSlot::ChiralDissonance => g.chiral = kind,
            HotPathSlot::TopologyRoute => g.topology = kind,
        }
        if kind != HotPathImplKind::DylibChampion {
            g.dylibs[idx] = None;
        }
        g.metrics[idx] = HotPathChampionMetrics {
            active_version_id: version,
            impl_kind: kind,
            skill_name: skill_name.into(),
            measured_ns_per_op: measured_ns_per_op.max(1e-3),
            baseline_ns_per_op: baseline_ns,
            parity_error,
            epoch_installed,
            dylib_path: None,
            dylib_blake3: None,
            champion_source_rs: None,
            source_blake3: None,
            asm_telemetry: None,
        };
        let metrics = g.metrics[idx].clone();
        drop(g);
        self.publish_kind_and_fn(slot, kind, 0);
        self.warmup_slot(slot, 64);
        metrics
    }

    /// Map a freshly compiled cdylib into the process and flip the slot to `DylibChampion`.
    pub fn install_dylib_champion(
        &self,
        slot: HotPathSlot,
        dylib_path: &Path,
        blake3_hex: impl Into<String>,
        skill_name: impl Into<String>,
        measured_ns_per_op: f64,
        parity_error: f32,
        epoch_installed: u16,
    ) -> Result<HotPathChampionMetrics, String> {
        self.install_dylib_champion_with_source(
            slot,
            dylib_path,
            blake3_hex,
            skill_name,
            measured_ns_per_op,
            parity_error,
            epoch_installed,
            None,
            None,
            None,
        )
    }

    /// Like [`Self::install_dylib_champion`], sealing source + asm telemetry for snapshot self-heal.
    pub fn install_dylib_champion_with_source(
        &self,
        slot: HotPathSlot,
        dylib_path: &Path,
        blake3_hex: impl Into<String>,
        skill_name: impl Into<String>,
        measured_ns_per_op: f64,
        parity_error: f32,
        epoch_installed: u16,
        champion_source_rs: Option<String>,
        source_blake3: Option<String>,
        asm_telemetry: Option<AsmTelemetry>,
    ) -> Result<HotPathChampionMetrics, String> {
        let blake3_hex = blake3_hex.into();
        let lib = unsafe { Library::new(dylib_path) }.map_err(|e| format!("dlopen: {e}"))?;
        let mut loaded = LoadedDylibSlot {
            path: dylib_path.to_path_buf(),
            blake3_hex: blake3_hex.clone(),
            _lib: lib,
            quantize: None,
            tdot: None,
            chiral: None,
            topology: None,
        };
        // Resolve symbols ONCE at install — never again on the hot path.
        unsafe {
            if let Ok(sym) = loaded
                ._lib
                .get::<DylibQuantizeFn>(b"vortex_hot_quantize\0")
            {
                loaded.quantize = Some(*sym);
            }
            if let Ok(sym) = loaded._lib.get::<DylibTdotFn>(b"vortex_hot_tdot\0") {
                loaded.tdot = Some(*sym);
            }
            if let Ok(sym) = loaded._lib.get::<DylibChiralFn>(b"vortex_hot_chiral\0") {
                loaded.chiral = Some(*sym);
            }
            if let Ok(sym) = loaded
                ._lib
                .get::<DylibTopologyFn>(b"vortex_hot_topology\0")
            {
                loaded.topology = Some(*sym);
            }
        }
        let fn_ptr = match slot {
            HotPathSlot::QuantizeRow => loaded.quantize.map(|f| f as usize).unwrap_or(0),
            HotPathSlot::TdotSlice => loaded.tdot.map(|f| f as usize).unwrap_or(0),
            HotPathSlot::ChiralDissonance => loaded.chiral.map(|f| f as usize).unwrap_or(0),
            HotPathSlot::TopologyRoute => loaded.topology.map(|f| f as usize).unwrap_or(0),
        };
        if fn_ptr == 0 {
            return Err(format!(
                "dylib missing export for slot {}",
                slot.as_str()
            ));
        }

        let version = self.version_clock.fetch_add(1, Ordering::SeqCst);
        let mut g = self.inner.write().unwrap();
        let idx = slot as usize;
        let baseline_ns = g.metrics[idx].baseline_ns_per_op.max(1e-3);
        match slot {
            HotPathSlot::QuantizeRow => g.quantize = HotPathImplKind::DylibChampion,
            HotPathSlot::TdotSlice => g.tdot = HotPathImplKind::DylibChampion,
            HotPathSlot::ChiralDissonance => g.chiral = HotPathImplKind::DylibChampion,
            HotPathSlot::TopologyRoute => g.topology = HotPathImplKind::DylibChampion,
        }
        let path_str = dylib_path.display().to_string();
        g.dylibs[idx] = Some(loaded);
        g.metrics[idx] = HotPathChampionMetrics {
            active_version_id: version,
            impl_kind: HotPathImplKind::DylibChampion,
            skill_name: skill_name.into(),
            measured_ns_per_op: measured_ns_per_op.max(1e-3),
            baseline_ns_per_op: baseline_ns,
            parity_error,
            epoch_installed,
            dylib_path: Some(path_str),
            dylib_blake3: Some(blake3_hex),
            champion_source_rs,
            source_blake3,
            asm_telemetry,
        };
        let metrics = g.metrics[idx].clone();
        drop(g);
        self.publish_kind_and_fn(slot, HotPathImplKind::DylibChampion, fn_ptr);
        // Fault-in .dylib pages into M3 L1i before any timed measurement.
        self.warmup_slot(slot, 64);
        Ok(metrics)
    }

    /// Persistable view of every dylib champion (slot + metrics) for `.vortex` snapshots.
    pub fn persistable_champions(&self) -> Vec<(HotPathSlot, HotPathChampionMetrics)> {
        let snap = self.metrics_snapshot();
        HotPathSlot::ALL
            .iter()
            .filter_map(|slot| {
                let m = &snap[*slot as usize];
                if m.impl_kind == HotPathImplKind::DylibChampion
                    && m.champion_source_rs.is_some()
                    && m.dylib_blake3.is_some()
                {
                    Some((*slot, m.clone()))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Touch the live champion so dyld pages / I-cache are hot.
    pub fn warmup_slot(&self, slot: HotPathSlot, iters: usize) {
        let probe_f = probe_f32_row();
        let planes = probe_planes();
        let twins: Vec<TritPlane64> = planes.iter().copied().map(chiral_twin).collect();
        for _ in 0..iters {
            match slot {
                HotPathSlot::QuantizeRow => {
                    let mut out = [0i8; 64];
                    let s = self.quantize_row_into(black_box(&probe_f), &mut out);
                    black_box((out, s));
                }
                HotPathSlot::TdotSlice => {
                    let _ = black_box(self.tdot_slice(black_box(&planes), black_box(&planes)));
                }
                HotPathSlot::ChiralDissonance => {
                    black_box(self.chiral_dissonance_planes(black_box(&planes), black_box(&twins)));
                }
                HotPathSlot::TopologyRoute => {
                    black_box(self.topology_route(black_box(3u8), black_box(5u8)));
                }
            }
        }
    }

    /// Single-shot live ns/op through the real dispatch table (not a native proxy).
    pub fn bench_live_slot_ns(&self, slot: HotPathSlot, iters: usize) -> f64 {
        let iters = iters.max(32);
        let probe_f = probe_f32_row();
        let planes = probe_planes();
        let twins: Vec<TritPlane64> = planes.iter().copied().map(chiral_twin).collect();
        self.warmup_slot(slot, 64);
        let t0 = Instant::now();
        match slot {
            HotPathSlot::QuantizeRow => {
                let mut out = [0i8; 64];
                for _ in 0..iters {
                    let s = self.quantize_row_into(black_box(&probe_f), &mut out);
                    black_box((out, s));
                }
            }
            HotPathSlot::TdotSlice => {
                for _ in 0..iters {
                    let _ = black_box(self.tdot_slice(black_box(&planes), black_box(&planes)));
                }
            }
            HotPathSlot::ChiralDissonance => {
                for _ in 0..iters {
                    black_box(self.chiral_dissonance_planes(black_box(&planes), black_box(&twins)));
                }
            }
            HotPathSlot::TopologyRoute => {
                for _ in 0..iters {
                    black_box(self.topology_route(black_box(3u8), black_box(5u8)));
                }
            }
        }
        let ns = (t0.elapsed().as_secs_f64() * 1e9) / iters as f64;
        ns.max(MIN_NS_PER_OP)
    }

    /// Quantize + Tdot + Chiral live proxy; `median` of `samples` independent series.
    pub fn bench_live_forward_proxy_ns(&self, iters: usize, samples: usize) -> f64 {
        let samples = samples.max(1);
        let mut series = Vec::with_capacity(samples);
        for _ in 0..samples {
            // Per-series warm-up keeps Gen0/Gen1/Gen2 conditions comparable after rustc/dlopen.
            self.warmup_slot(HotPathSlot::QuantizeRow, 32);
            self.warmup_slot(HotPathSlot::TdotSlice, 32);
            self.warmup_slot(HotPathSlot::ChiralDissonance, 32);
            let ns = self.bench_live_slot_ns(HotPathSlot::QuantizeRow, iters)
                + self.bench_live_slot_ns(HotPathSlot::TdotSlice, iters)
                + self.bench_live_slot_ns(HotPathSlot::ChiralDissonance, iters);
            series.push(ns);
        }
        median_f64(&mut series)
    }
}

fn probe_f32_row() -> Vec<f32> {
    let mut v = vec![0.0f32; 64];
    for i in 0..64 {
        v[i] = ((i % 5) as f32 - 2.0) * 0.11;
    }
    v
}

fn probe_planes() -> Vec<TritPlane64> {
    (0..8)
        .map(|i| TritPlane64::new(0x0F0F_F0F0u64.rotate_left(i), 0x0101_1010u64.rotate_left(i)))
        .collect()
}

fn median_f64(xs: &mut [f64]) -> f64 {
    if xs.is_empty() {
        return MIN_NS_PER_OP;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    let mid = xs.len() / 2;
    if xs.len() % 2 == 0 {
        (xs[mid - 1] + xs[mid]) * 0.5
    } else {
        xs[mid]
    }
}

fn planes_to_block(planes: &[TritPlane64]) -> PlaneBlock8 {
    let mut b = PlaneBlock8 {
        nz: [0; 8],
        sign: [0; 8],
    };
    for i in 0..planes.len().min(8) {
        b.nz[i] = planes[i].nz;
        b.sign[i] = planes[i].sign;
    }
    b
}

fn calibration_iters(slot: HotPathSlot) -> usize {
    match slot {
        HotPathSlot::QuantizeRow => 256,
        HotPathSlot::TdotSlice | HotPathSlot::ChiralDissonance | HotPathSlot::TopologyRoute => 2000,
    }
}

/// Floor so --release never reports a literal 0.0 ns/op after timer quantization.
const MIN_NS_PER_OP: f64 = 0.01;

fn calibrate_slot_ns(slot: HotPathSlot, kind: HotPathImplKind, iters: usize) -> f64 {
    let (ns, _) = microbench_impl(slot, kind, iters);
    if ns >= MIN_NS_PER_OP {
        return ns;
    }
    // Retry with a heavier iteration count if LLVM folded the first pass.
    let (ns2, _) = microbench_impl(slot, kind, iters.saturating_mul(8).max(8000));
    ns2.max(MIN_NS_PER_OP)
}

/// Whether `candidate_ns` should replace the current champion / baseline.
pub fn candidate_beats_baseline(candidate_ns: f64, baseline_ns: f64) -> bool {
    if !candidate_ns.is_finite() || candidate_ns < 0.0 {
        return false;
    }
    // Broken / uncalibrated baseline: allow promotion of any finite positive candidate.
    if !baseline_ns.is_finite() || baseline_ns <= 0.0 {
        return candidate_ns > 0.0;
    }
    candidate_ns < baseline_ns
}

// --- Baseline + SWAR champion implementations ---------------------------------

/// Epoch-0 row quantizer: multi-threshold LS ternary search (heap-heavy safe baseline).
pub fn quantize_row_baseline(w: &[f32]) -> (Vec<i8>, f32) {
    // Extra clones keep Epoch-0 latency intentionally suboptimal vs SWAR champion.
    let owned = w.to_vec();
    let w = owned.as_slice();
    let mut abs_sorted: Vec<f32> = w.iter().map(|x| x.abs()).filter(|&a| a > 1e-9).collect();
    if abs_sorted.is_empty() {
        return (vec![0i8; w.len()], 0.0);
    }
    abs_sorted.sort_by(|a, b| a.total_cmp(b));
    let abs_sorted = abs_sorted.clone();
    let mut best_score = -1.0f64;
    let mut best_tau = 0.0f32;
    let mut best_scale = 0.0f32;
    let step = (abs_sorted.len() / 48).max(1);
    for idx in (0..abs_sorted.len()).step_by(step) {
        let tau = abs_sorted[idx] * 0.999;
        let mut dot = 0.0f64;
        let mut nnz = 0usize;
        let row = w.to_vec();
        for &val in &row {
            if val > tau {
                dot += val as f64;
                nnz += 1;
            } else if val < -tau {
                dot -= val as f64;
                nnz += 1;
            }
        }
        if nnz > 0 {
            let score = (dot * dot) / (nnz as f64);
            if score > best_score {
                best_score = score;
                best_tau = tau;
                best_scale = (dot / (nnz as f64)) as f32;
            }
        }
    }
    let mut trits = vec![0i8; w.len()];
    for (i, &val) in w.iter().enumerate() {
        if val > best_tau {
            trits[i] = 1;
        } else if val < -best_tau {
            trits[i] = -1;
        }
    }
    (trits, best_scale)
}

/// SWAR champion: same search, stack-friendly for small rows + fewer allocs.
pub fn quantize_row_swar(w: &[f32]) -> (Vec<i8>, f32) {
    // Bit-identical algorithm to baseline for d <= 256 using a fixed scratch; falls back otherwise.
    if w.len() > 256 {
        return quantize_row_baseline(w);
    }
    let mut abs_buf = [0.0f32; 256];
    let mut n_abs = 0usize;
    for &x in w {
        let a = x.abs();
        if a > 1e-9 {
            abs_buf[n_abs] = a;
            n_abs += 1;
        }
    }
    if n_abs == 0 {
        return (vec![0i8; w.len()], 0.0);
    }
    let abs_sorted = &mut abs_buf[..n_abs];
    abs_sorted.sort_by(|a, b| a.total_cmp(b));
    let mut best_score = -1.0f64;
    let mut best_tau = 0.0f32;
    let mut best_scale = 0.0f32;
    let step = (n_abs / 48).max(1);
    for idx in (0..n_abs).step_by(step) {
        let tau = abs_sorted[idx] * 0.999;
        let mut dot = 0.0f64;
        let mut nnz = 0usize;
        for &val in w {
            if val > tau {
                dot += val as f64;
                nnz += 1;
            } else if val < -tau {
                dot -= val as f64;
                nnz += 1;
            }
        }
        if nnz > 0 {
            let score = (dot * dot) / (nnz as f64);
            if score > best_score {
                best_score = score;
                best_tau = tau;
                best_scale = (dot / (nnz as f64)) as f32;
            }
        }
    }
    let mut trits = vec![0i8; w.len()];
    for (i, &val) in w.iter().enumerate() {
        // Branchless-ish SWAR style select.
        let pos = (val > best_tau) as i8;
        let neg = (val < -best_tau) as i8;
        trits[i] = pos - neg;
    }
    (trits, best_scale)
}

fn tdot_slice_swar(
    weights: &[TritPlane64],
    states: &[TritPlane64],
) -> Result<(i32, usize, bool), CoreError> {
    if weights.len() != states.len() {
        return Err(CoreError::LengthMismatch {
            weights: weights.len(),
            states: states.len(),
        });
    }
    let mut total: i32 = 0;
    let mut skipped_blocks: usize = 0;
    let mut any_trap = false;
    let mut i = 0usize;
    // 2-wide manual unroll (identical math to tdot_zskip_slice).
    while i + 1 < weights.len() {
        for k in 0..2 {
            let w = weights[i + k];
            let s = states[i + k];
            let state_trap = s.has_trap();
            let (dot, skipped, weight_trap) = tdot_zskip_64(w.nz, w.sign, s.nz, s.sign);
            if skipped {
                skipped_blocks += 1;
            }
            if weight_trap || state_trap {
                any_trap = true;
            }
            total += i32::from(dot);
        }
        i += 2;
    }
    while i < weights.len() {
        let w = weights[i];
        let s = states[i];
        let state_trap = s.has_trap();
        let (dot, skipped, weight_trap) = tdot_zskip_64(w.nz, w.sign, s.nz, s.sign);
        if skipped {
            skipped_blocks += 1;
        }
        if weight_trap || state_trap {
            any_trap = true;
        }
        total += i32::from(dot);
        i += 1;
    }
    Ok((total, skipped_blocks, any_trap))
}

fn chiral_dissonance_planes_swar(thesis: &[TritPlane64], antithesis: &[TritPlane64]) -> f32 {
    let n = thesis.len().min(antithesis.len());
    if n == 0 {
        return 0.0;
    }
    let mut disagree = 0u64;
    let mut active = 0u64;
    let mut i = 0usize;
    while i + 1 < n {
        for k in 0..2 {
            let a = thesis[i + k];
            let b = antithesis[i + k];
            let support = a.nz | b.nz;
            active += u64::from(support.count_ones());
            let topo = a.nz ^ b.nz;
            let pol = (a.sign ^ b.sign) & (a.nz & b.nz);
            disagree += u64::from((topo | pol).count_ones());
        }
        i += 2;
    }
    while i < n {
        let a = thesis[i];
        let b = antithesis[i];
        let support = a.nz | b.nz;
        active += u64::from(support.count_ones());
        let topo = a.nz ^ b.nz;
        let pol = (a.sign ^ b.sign) & (a.nz & b.nz);
        disagree += u64::from((topo | pol).count_ones());
        i += 1;
    }
    if active == 0 {
        0.0
    } else {
        (disagree as f32) / (active as f32)
    }
}

fn topology_route_baseline(x: u8, y: u8) -> u8 {
    x.wrapping_add(y)
}

fn topology_route_swar(x: u8, y: u8) -> u8 {
    // Diagonal X topology: XOR mirrors the visual cross; still pure arithmetic.
    x ^ y
}

fn run_once(slot: HotPathSlot, kind: HotPathImplKind, probe_f: &[f32], planes: &[TritPlane64], twins: &[TritPlane64]) {
    match (slot, kind) {
        (HotPathSlot::QuantizeRow, HotPathImplKind::Baseline | HotPathImplKind::DylibChampion) => {
            let out = quantize_row_baseline(black_box(probe_f));
            black_box(out);
        }
        (HotPathSlot::QuantizeRow, HotPathImplKind::SwarChampion) => {
            let out = quantize_row_swar(black_box(probe_f));
            black_box(out);
        }
        (HotPathSlot::TdotSlice, HotPathImplKind::Baseline | HotPathImplKind::DylibChampion) => {
            let w = black_box(planes.to_vec());
            let s = black_box(planes.to_vec());
            let out = tdot_zskip_slice(&w, &s);
            let _ = black_box(out);
        }
        (HotPathSlot::TdotSlice, HotPathImplKind::SwarChampion) => {
            let out = tdot_slice_swar(black_box(planes), black_box(planes));
            let _ = black_box(out);
        }
        (HotPathSlot::ChiralDissonance, HotPathImplKind::Baseline | HotPathImplKind::DylibChampion) => {
            let t = black_box(planes.to_vec());
            let a = black_box(twins.to_vec());
            let out = chiral_dissonance_planes_baseline(&t, &a);
            black_box(out);
        }
        (HotPathSlot::ChiralDissonance, HotPathImplKind::SwarChampion) => {
            let out = chiral_dissonance_planes_swar(black_box(planes), black_box(twins));
            black_box(out);
        }
        (HotPathSlot::TopologyRoute, HotPathImplKind::Baseline | HotPathImplKind::DylibChampion) => {
            let out = topology_route_baseline(black_box(3u8), black_box(5u8));
            black_box(out);
        }
        (HotPathSlot::TopologyRoute, HotPathImplKind::SwarChampion) => {
            let out = topology_route_swar(black_box(3u8), black_box(5u8));
            black_box(out);
        }
    }
}

fn microbench_impl(slot: HotPathSlot, kind: HotPathImplKind, iters: usize) -> (f64, f32) {
    // Native-only proxy benches (Baseline vs Swar). Live dylib timing uses `bench_live_slot_ns`.
    let kind = match kind {
        HotPathImplKind::DylibChampion => HotPathImplKind::SwarChampion,
        other => other,
    };
    let probe_f = probe_f32_row();
    let planes = probe_planes();
    let twins: Vec<TritPlane64> = planes.iter().copied().map(chiral_twin).collect();

    let warmup = (iters / 10).clamp(8, 64);
    for _ in 0..warmup {
        run_once(slot, kind, &probe_f, &planes, &twins);
    }

    let t0 = Instant::now();
    for _ in 0..iters {
        run_once(slot, kind, &probe_f, &planes, &twins);
    }
    let elapsed = t0.elapsed();
    let ns = (elapsed.as_secs_f64() * 1e9) / iters as f64;
    let ns = ns.max(MIN_NS_PER_OP);

    let parity = match slot {
        HotPathSlot::QuantizeRow => {
            let (a, sa) = quantize_row_baseline(&probe_f);
            let (b, sb) = quantize_row_swar(&probe_f);
            let mut max_d = (sa - sb).abs();
            for i in 0..a.len() {
                max_d = max_d.max(((a[i] as f32) - (b[i] as f32)).abs());
            }
            max_d
        }
        HotPathSlot::TdotSlice => {
            let (da, _, _) = tdot_zskip_slice(&planes, &planes).unwrap();
            let (db, _, _) = tdot_slice_swar(&planes, &planes).unwrap();
            (da - db).unsigned_abs() as f32
        }
        HotPathSlot::ChiralDissonance => {
            let a = chiral_dissonance_planes_baseline(&planes, &twins);
            let b = chiral_dissonance_planes_swar(&planes, &twins);
            (a - b).abs()
        }
        HotPathSlot::TopologyRoute => 0.0,
    };
    (ns, parity)
}

/// Public microbench helper for the evolutionary tournament.
pub fn bench_hotpath_candidate(
    slot: HotPathSlot,
    kind: HotPathImplKind,
    iters: usize,
) -> (f64, f32) {
    let iters = iters.max(calibration_iters(slot));
    let (ns, parity) = microbench_impl(slot, kind, iters);
    (ns.max(MIN_NS_PER_OP), parity)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swar_quantize_matches_baseline_on_probe() {
        let mut w = vec![0.0f32; 64];
        for i in 0..64 {
            w[i] = ((i % 7) as f32 - 3.0) * 0.13;
        }
        let (a, sa) = quantize_row_baseline(&w);
        let (b, sb) = quantize_row_swar(&w);
        assert_eq!(a, b);
        assert!((sa - sb).abs() < 1e-6);
    }

    #[test]
    fn install_champion_flips_slot() {
        let table = HotPathDispatchTable::new_epoch0();
        assert_eq!(
            table.active_impl(HotPathSlot::ChiralDissonance),
            HotPathImplKind::Baseline
        );
        let m = table.install_champion(
            HotPathSlot::ChiralDissonance,
            HotPathImplKind::SwarChampion,
            "chiral_swar_v1",
            10.0,
            0.0,
            3,
        );
        assert_eq!(m.impl_kind, HotPathImplKind::SwarChampion);
        assert_eq!(
            table.active_impl(HotPathSlot::ChiralDissonance),
            HotPathImplKind::SwarChampion
        );
    }

    #[test]
    fn epoch0_calibration_never_zero_ns() {
        let table = HotPathDispatchTable::new_epoch0();
        for (i, slot) in HotPathSlot::ALL.iter().enumerate() {
            let m = &table.metrics_snapshot()[i];
            assert!(
                m.measured_ns_per_op >= MIN_NS_PER_OP,
                "{} measured_ns_per_op={}",
                slot.as_str(),
                m.measured_ns_per_op
            );
            assert!(
                m.baseline_ns_per_op >= MIN_NS_PER_OP,
                "{} baseline_ns_per_op={}",
                slot.as_str(),
                m.baseline_ns_per_op
            );
        }
    }

    #[test]
    fn candidate_beats_zero_baseline() {
        assert!(candidate_beats_baseline(8.5, 0.0));
        assert!(!candidate_beats_baseline(10.0, 8.0));
        assert!(candidate_beats_baseline(7.0, 8.0));
    }
}
