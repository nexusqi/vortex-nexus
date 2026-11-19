#![forbid(unsafe_code)]

//! # vortex-organ-vision
//!
//! Autonomous vision patch organ: sandbox-isolated raster I/O → 8×8 patches →
//! Block-64 2D FWHT → ternary `TritPlane64` visual tokens.

use thiserror::Error;
use vortex_core::TritPlane64;
use vortex_foundry::{
    fwht_block64_slice, pack_trits_to_planes, pad_to_block64, quantize_ternary, FoundryError,
};
use vortex_sandbox_wasm::{FuelLimitedSandbox, SandboxError, SandboxPolicy, SandboxReport};

pub const VISION_PATCH: usize = 8;
pub const VISION_PATCH_LANES: usize = VISION_PATCH * VISION_PATCH; // 64 == TritPlane64 atom

#[derive(Debug, Error)]
pub enum VisionOrganError {
    #[error("sandbox: {0}")]
    Sandbox(#[from] SandboxError),
    #[error("foundry: {0}")]
    Foundry(#[from] FoundryError),
    #[error("image: {0}")]
    Image(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RasterImage {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    /// Row-major luminance samples in `0..255` (grayscale; RGB collapsed via luma).
    pub luma: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct VisionFingerprint {
    pub planes: Vec<TritPlane64>,
    pub patch_rows: usize,
    pub patch_cols: usize,
    pub label_hint: String,
    pub sandbox: SandboxReport,
}

/// Candidate organ source verified by `RustcMentor` during `/evolve-vision`.
pub fn draft_vision_organ_source() -> &'static str {
    r#"#![forbid(unsafe_code)]

/// Vision patch organ: 8x8 raster → Block-64 FWHT atom → ternary visual token.
pub fn vision_patch_encode_luma(patch64: &[f32; 64], tau: f32) -> [i8; 64] {
    let mut out = [0i8; 64];
    for i in 0..64 {
        let x = patch64[i];
        out[i] = if x > tau {
            1
        } else if x < -tau {
            -1
        } else {
            0
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_nonzero_patch() {
        let mut p = [0.0f32; 64];
        p[0] = 2.0;
        p[1] = -2.0;
        let t = vision_patch_encode_luma(&p, 0.5);
        assert_eq!(t[0], 1);
        assert_eq!(t[1], -1);
        assert_eq!(t[2], 0);
    }
}
"#
}

/// Parses PPM (P6/P3), PGM (P5/P2), or raw grayscale bytes inside a fuel-limited sandbox.
pub fn parse_image_sandboxed(
    sandbox: &FuelLimitedSandbox,
    bytes: &[u8],
    raw_fallback_wh: Option<(usize, usize)>,
) -> Result<(RasterImage, SandboxReport), VisionOrganError> {
    let mem = bytes.len().saturating_mul(4).saturating_add(4096);
    let fuel = (bytes.len() as u64).saturating_add(64).min(sandbox.policy().max_fuel);
    let owned = bytes.to_vec();
    let (img, report) = sandbox.execute_io_closure(mem, fuel, move || {
        parse_image_bytes(&owned, raw_fallback_wh).map_err(|e| e.to_string())
    })?;
    Ok((img, report))
}

fn parse_image_bytes(
    bytes: &[u8],
    raw_fallback_wh: Option<(usize, usize)>,
) -> Result<RasterImage, VisionOrganError> {
    if bytes.len() >= 2 && bytes[0] == b'P' {
        match bytes[1] {
            b'5' | b'2' => return parse_pnm(bytes, true),
            b'6' | b'3' => return parse_pnm(bytes, false),
            _ => {}
        }
    }
    if let Some((w, h)) = raw_fallback_wh {
        if bytes.len() < w.saturating_mul(h) {
            return Err(VisionOrganError::Image(format!(
                "raw buffer too small for {w}x{h}"
            )));
        }
        return Ok(RasterImage {
            width: w,
            height: h,
            channels: 1,
            luma: bytes[..w * h].to_vec(),
        });
    }
    Err(VisionOrganError::Image(
        "unsupported image format (need PPM/PGM or raw WxH)".into(),
    ))
}

fn parse_pnm(bytes: &[u8], gray: bool) -> Result<RasterImage, VisionOrganError> {
    let header_end = find_pnm_payload_offset(bytes)?;
    let header = std::str::from_utf8(&bytes[..header_end])
        .map_err(|e| VisionOrganError::Image(e.to_string()))?;
    let mut parts = header.split_whitespace();
    let magic = parts
        .next()
        .ok_or_else(|| VisionOrganError::Image("missing PNM magic".into()))?;
    let w: usize = parts
        .next()
        .ok_or_else(|| VisionOrganError::Image("missing width".into()))?
        .parse()
        .map_err(|e: std::num::ParseIntError| VisionOrganError::Image(e.to_string()))?;
    let h: usize = parts
        .next()
        .ok_or_else(|| VisionOrganError::Image("missing height".into()))?
        .parse()
        .map_err(|e: std::num::ParseIntError| VisionOrganError::Image(e.to_string()))?;
    let maxv: usize = parts
        .next()
        .ok_or_else(|| VisionOrganError::Image("missing maxval".into()))?
        .parse()
        .map_err(|e: std::num::ParseIntError| VisionOrganError::Image(e.to_string()))?;
    if w == 0 || h == 0 || maxv == 0 || maxv > 255 {
        return Err(VisionOrganError::Image("invalid PNM header".into()));
    }
    let payload = &bytes[header_end..];
    let channels = if gray { 1 } else { 3 };
    let needed = w * h * channels;
    if matches!(magic, "P5" | "P6") {
        if payload.len() < needed {
            return Err(VisionOrganError::Image("truncated PNM payload".into()));
        }
        let luma = if gray {
            payload[..needed].to_vec()
        } else {
            payload[..needed]
                .chunks_exact(3)
                .map(|rgb| {
                    ((rgb[0] as u32 * 77 + rgb[1] as u32 * 150 + rgb[2] as u32 * 29) / 256) as u8
                })
                .collect()
        };
        return Ok(RasterImage {
            width: w,
            height: h,
            channels,
            luma,
        });
    }
    // P2 / P3 ASCII — payload is text too.
    let ascii = std::str::from_utf8(payload).map_err(|e| VisionOrganError::Image(e.to_string()))?;
    let nums: Result<Vec<u8>, _> = ascii
        .split_whitespace()
        .take(needed)
        .map(|s| {
            s.parse::<u16>()
                .map(|v| v.min(255) as u8)
                .map_err(|e| VisionOrganError::Image(e.to_string()))
        })
        .collect();
    let nums = nums?;
    if nums.len() < needed {
        return Err(VisionOrganError::Image("truncated ASCII PNM".into()));
    }
    let luma = if gray {
        nums
    } else {
        nums.chunks_exact(3)
            .map(|rgb| {
                ((rgb[0] as u32 * 77 + rgb[1] as u32 * 150 + rgb[2] as u32 * 29) / 256) as u8
            })
            .collect()
    };
    Ok(RasterImage {
        width: w,
        height: h,
        channels,
        luma,
    })
}

fn find_pnm_payload_offset(bytes: &[u8]) -> Result<usize, VisionOrganError> {
    // Skip magic + whitespace-separated header fields; payload starts after 3 numeric fields
    // for binary P5/P6 (width, height, maxval) following a single whitespace.
    let mut i = 0usize;
    let mut fields = 0usize;
    while i < bytes.len() && fields < 4 {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        fields += 1;
    }
    if fields < 4 {
        return Err(VisionOrganError::Image("incomplete PNM header".into()));
    }
    Ok(i)
}

/// Structural geometry invariants for an 8×8 patch (pixel-domain + high-pass FWHT).
#[derive(Clone, Copy, Debug, Default)]
pub struct PatchStructureStats {
    pub mean_luma: f32,
    pub diag_main: f32,
    pub diag_anti: f32,
    pub perimeter: f32,
    pub interior: f32,
    pub energy_h: f32,
    pub energy_v: f32,
    pub energy_diag_fwht: f32,
    pub energy_ac: f32,
}

/// Cuts the raster into 8×8 patches, zero-mean high-pass Block-64 FWHT, quantizes to `TritPlane64`.
pub fn encode_vision_patches(img: &RasterImage) -> Result<VisionFingerprint, VisionOrganError> {
    let pr = (img.height / VISION_PATCH).max(1);
    let pc = (img.width / VISION_PATCH).max(1);
    let mut planes = Vec::with_capacity(pr * pc);
    let mut agg = PatchStructureStats::default();
    let mut patches = 0usize;

    for py in 0..pr {
        for px in 0..pc {
            let mut block = vec![0.0f32; pad_to_block64(VISION_PATCH_LANES)];
            let mut pix = [0.0f32; VISION_PATCH_LANES];
            for dy in 0..VISION_PATCH {
                for dx in 0..VISION_PATCH {
                    let y = (py * VISION_PATCH + dy).min(img.height.saturating_sub(1));
                    let x = (px * VISION_PATCH + dx).min(img.width.saturating_sub(1));
                    let v = img.luma[y * img.width + x] as f32 / 255.0;
                    let centered = v * 2.0 - 1.0;
                    pix[dy * VISION_PATCH + dx] = v;
                    block[dy * VISION_PATCH + dx] = centered;
                }
            }
            let st = patch_structure_stats(&pix);
            agg.mean_luma += st.mean_luma;
            agg.diag_main += st.diag_main;
            agg.diag_anti += st.diag_anti;
            agg.perimeter += st.perimeter;
            agg.interior += st.interior;

            // Zero-mean high-pass: subtract spatial DC before FWHT so TritPlane encodes shape.
            let mean = block[..VISION_PATCH_LANES].iter().sum::<f32>() / VISION_PATCH_LANES as f32;
            for x in &mut block[..VISION_PATCH_LANES] {
                *x -= mean;
            }
            fwht_block64_slice(&mut block)?;
            // Explicitly kill residual DC bin (FWHT[0]).
            block[0] = 0.0;
            agg.energy_h += block[1].abs() + block[2].abs() + block[4].abs();
            agg.energy_v += block[8].abs() + block[16].abs() + block[32].abs();
            agg.energy_diag_fwht += block[9].abs() + block[18].abs() + block[36].abs();
            agg.energy_ac += block[1..VISION_PATCH_LANES].iter().map(|x| x.abs()).sum::<f32>();

            let trits = quantize_ternary(
                &block[..VISION_PATCH_LANES],
                absmean_tau(&block[..VISION_PATCH_LANES]),
            );
            let packed = pack_trits_to_planes(&trits)?;
            planes.extend_from_slice(&packed);
            patches += 1;
        }
    }

    let n = patches.max(1) as f32;
    agg.mean_luma /= n;
    agg.diag_main /= n;
    agg.diag_anti /= n;
    agg.perimeter /= n;
    agg.interior /= n;
    agg.energy_h /= n;
    agg.energy_v /= n;
    agg.energy_diag_fwht /= n;
    agg.energy_ac /= n;
    let label_hint = classify_geometry_structural(&agg);
    Ok(VisionFingerprint {
        planes,
        patch_rows: pr,
        patch_cols: pc,
        label_hint: label_hint.to_string(),
        sandbox: SandboxReport {
            fuel_consumed: 0,
            zero_skipped_blocks: 0,
            output_sum: 0,
        },
    })
}

fn absmean_tau(x: &[f32]) -> f32 {
    let m = x.iter().map(|v| v.abs()).sum::<f32>() / (x.len().max(1) as f32);
    (m * 0.7).max(1e-4)
}

/// Pixel-domain quadrant / polar-ish invariants for an 8×8 luminance patch (`0..1`).
pub fn patch_structure_stats(pix: &[f32; VISION_PATCH_LANES]) -> PatchStructureStats {
    let mut mean = 0.0f32;
    let mut diag_main = 0.0f32;
    let mut diag_anti = 0.0f32;
    let mut perimeter = 0.0f32;
    let mut interior = 0.0f32;
    for y in 0..VISION_PATCH {
        for x in 0..VISION_PATCH {
            let v = pix[y * VISION_PATCH + x];
            mean += v;
            if x == y {
                diag_main += v;
            }
            if x + y == VISION_PATCH - 1 {
                diag_anti += v;
            }
            let on_border =
                x == 0 || y == 0 || x == VISION_PATCH - 1 || y == VISION_PATCH - 1;
            if on_border {
                perimeter += v;
            } else {
                interior += v;
            }
        }
    }
    mean /= VISION_PATCH_LANES as f32;
    diag_main /= VISION_PATCH as f32;
    diag_anti /= VISION_PATCH as f32;
    perimeter /= (VISION_PATCH * 4 - 4) as f32; // outer frame cells
    interior /= ((VISION_PATCH - 2) * (VISION_PATCH - 2)) as f32;
    PatchStructureStats {
        mean_luma: mean,
        diag_main,
        diag_anti,
        perimeter,
        interior,
        ..Default::default()
    }
}

/// High-pass structural labels: geometry of form, not DC brightness.
pub fn classify_geometry_structural(s: &PatchStructureStats) -> &'static str {
    let diag = (s.diag_main + s.diag_anti) * 0.5;
    let ring_score = s.perimeter - s.interior;
    let cross_score = diag - s.interior.max(s.mean_luma * 0.5);
    let hv = s.energy_h + s.energy_v;
    let ac = s.energy_ac.max(1e-6);

    if s.mean_luma > 0.92 && s.energy_ac < 0.15 {
        return "blank_bright_field";
    }
    if s.mean_luma < 0.08 && s.energy_ac < 0.15 {
        return "blank_dark_field";
    }
    // Hollow ring / frame: bright perimeter, dark interior.
    if ring_score > 0.35 && s.perimeter > 0.55 && s.interior < 0.35 {
        return "hollow_ring_loop";
    }
    // Diagonal X-cross: both diagonals lit, interior not a filled blob.
    if s.diag_main > 0.55
        && s.diag_anti > 0.55
        && cross_score > 0.15
        && s.interior < 0.55
    {
        return "diagonal_cross_x";
    }
    // Axis-aligned plus.
    if s.energy_h > 0.2 && s.energy_v > 0.2 && (s.energy_h - s.energy_v).abs() / ac < 0.35 {
        if s.energy_diag_fwht < hv * 0.45 {
            return "axis_aligned_cross_plus";
        }
    }
    if s.energy_h > s.energy_v * 1.4 && s.energy_h / ac > 0.25 {
        return "horizontal_bars";
    }
    if s.energy_v > s.energy_h * 1.4 && s.energy_v / ac > 0.25 {
        return "vertical_bars";
    }
    if s.interior > 0.55 && ring_score < 0.15 && diag < 0.45 {
        return "dense_blob_fill";
    }
    if s.energy_diag_fwht > hv * 0.55 && diag > 0.4 {
        return "diagonal_cross_x";
    }
    "geometric_figure"
}

/// Projects visual `TritPlane64` fingerprints into shared JEV / Hadamard context space
/// so vision can fuse with text prompts inside [`VortexResonanceEngine`] / donor decode.
#[derive(Clone, Debug)]
pub struct CrossModalProjector {
    /// Dense visual prefix state in `d_model` (Block-64 FWHT mixed).
    pub visual_prefix_state: Vec<f32>,
    /// Compact visual prefix token ids (for prepending into the autoregressive window).
    pub prefix_token_ids: Vec<u16>,
    /// Stable fingerprint hash used to condition code scaffolds.
    pub fingerprint_u64: u64,
    pub label_hint: String,
}

impl CrossModalProjector {
    /// Maps vision planes → Hadamard prefix state + discrete visual tokens.
    pub fn project(
        planes: &[TritPlane64],
        label_hint: &str,
        d_model: usize,
        vocab_size: usize,
    ) -> Result<Self, VisionOrganError> {
        let d = d_model.max(64);
        let pad = pad_to_block64(d);
        let mut state = vec![0.0f32; pad];
        let mut fp: u64 = 0xcbf2_9ce4_8422_2325;
        for (i, p) in planes.iter().enumerate() {
            fp ^= p.nz;
            fp = fp.wrapping_mul(0x1000_0000_01b3);
            fp ^= p.sign;
            let base = (i * 7) % pad;
            for lane in 0..64usize {
                let bit = 1u64 << lane;
                let v = if p.nz & bit == 0 {
                    0.0
                } else if p.sign & bit != 0 {
                    -1.0
                } else {
                    1.0
                };
                state[(base + lane) % pad] += v;
            }
        }
        fwht_block64_slice(&mut state)?;
        // Truncate / pad to exact d_model.
        let mut visual_prefix_state = vec![0.0f32; d];
        let n = d.min(pad);
        visual_prefix_state[..n].copy_from_slice(&state[..n]);

        let vocab = vocab_size.max(64);
        let mut prefix_token_ids = Vec::with_capacity(planes.len().min(16).max(4));
        for (i, p) in planes.iter().take(16).enumerate() {
            let mix = p.nz ^ p.sign.rotate_left((i as u32) + 1);
            let tok = ((mix as usize) % (vocab.saturating_sub(1)).max(1)) as u16;
            prefix_token_ids.push(tok);
        }
        while prefix_token_ids.len() < 4 {
            prefix_token_ids.push((fp as u16).wrapping_add(prefix_token_ids.len() as u16) % vocab as u16);
        }

        Ok(Self {
            visual_prefix_state,
            prefix_token_ids,
            fingerprint_u64: fp,
            label_hint: label_hint.to_string(),
        })
    }

    /// Fuses visual prefix state with a text embedding via elementwise Hadamard (⊕ in ±1 space).
    pub fn fuse_with_text_embed(&self, text_embed: &[f32]) -> Vec<f32> {
        let n = self.visual_prefix_state.len().max(text_embed.len());
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            let v = self
                .visual_prefix_state
                .get(i)
                .copied()
                .unwrap_or(0.0);
            let t = text_embed.get(i).copied().unwrap_or(0.0);
            out[i] = (v + t) * 0.5;
        }
        out
    }

    /// Emits a Rust snippet whose **algorithmic structure** depends on the geometric label.
    pub fn conditioned_rust_scaffold(&self, question: &str) -> String {
        let tag = sanitize_ident(&self.label_hint);
        let magic = self.fingerprint_u64;
        let q = question.trim();
        let code_like = {
            let l = q.to_ascii_lowercase();
            l.contains("code")
                || q.contains("fn ")
                || l.contains("rust")
                || l.contains("функц")
                || l.contains("route")
                || l.contains("topology")
        };
        if !code_like {
            return format!(
                "Visual pattern `{hint}` (fp=0x{magic:016x}) fused with prompt: {q}",
                hint = self.label_hint,
                magic = magic,
                q = q,
            );
        }
        let body = match self.label_hint.as_str() {
            "diagonal_cross_x" => format!(
                "/// Diagonal X-topology router: XOR of row/col mirrors the visual diagonals.\n\
pub fn route_topology(x: u8, y: u8) -> u8 {{\n\
    let mirror = x ^ y;\n\
    mirror.wrapping_add(((0x{magic:016x}u64 >> ((x & 7) * 8)) & 0xFF) as u8)\n\
}}\n\
\n\
pub fn vision_pattern_{tag}() -> u64 {{ 0x{magic:016x}u64 }}\n\
pub fn describe_pattern() -> &'static str {{ \"diagonal_cross_x\" }}\n"
            ),
            "hollow_ring_loop" => format!(
                "/// Hollow ring / perimeter router: walk the frame, skip the dark interior.\n\
pub fn route_topology(x: u8, y: u8) -> u8 {{\n\
    let on_rim = x == 0 || y == 0 || x == 7 || y == 7;\n\
    if on_rim {{\n\
        x.wrapping_add(y).wrapping_add(((0x{magic:016x}u64 >> 8) & 0xFF) as u8)\n\
    }} else {{\n\
        0 // interior is hollow\n\
    }}\n\
}}\n\
\n\
pub fn vision_pattern_{tag}() -> u64 {{ 0x{magic:016x}u64 }}\n\
pub fn describe_pattern() -> &'static str {{ \"hollow_ring_loop\" }}\n"
            ),
            "axis_aligned_cross_plus" => format!(
                "pub fn route_topology(x: u8, y: u8) -> u8 {{\n\
    if x == 4 || y == 4 {{ x.wrapping_add(y) }} else {{ 0 }}\n\
}}\n\
pub fn vision_pattern_{tag}() -> u64 {{ 0x{magic:016x}u64 }}\n\
pub fn describe_pattern() -> &'static str {{ \"axis_aligned_cross_plus\" }}\n"
            ),
            other => format!(
                "pub fn route_topology(x: u8, y: u8) -> u8 {{\n\
    x.wrapping_mul(3).wrapping_add(y).wrapping_add(((0x{magic:016x}u64) & 0xFF) as u8)\n\
}}\n\
pub fn vision_pattern_{tag}() -> u64 {{ 0x{magic:016x}u64 }}\n\
pub fn describe_pattern() -> &'static str {{ \"{other}\" }}\n"
            ),
        };
        format!(
            "#![forbid(unsafe_code)]\n\
/// Vision-conditioned scaffold for `{hint}` (fp=0x{magic:016x}).\n\
{body}\n\
#[cfg(test)]\n\
mod tests {{\n\
    use super::*;\n\
    #[test]\n\
    fn fingerprint_and_route() {{\n\
        assert_eq!(vision_pattern_{tag}(), 0x{magic:016x}u64);\n\
        assert_eq!(describe_pattern(), \"{hint}\");\n\
        let _ = route_topology(1, 2);\n\
    }}\n\
}}\n",
            hint = self.label_hint.replace('"', "'"),
            magic = magic,
            body = body,
            tag = tag,
        )
    }
}

fn sanitize_ident(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "pattern".into()
    } else {
        trimmed.chars().take(24).collect()
    }
}

/// Full encode path: sandbox-parse bytes → FWHT patches → ternary fingerprint.
pub fn ingest_vision_bytes(
    bytes: &[u8],
    raw_fallback_wh: Option<(usize, usize)>,
) -> Result<VisionFingerprint, VisionOrganError> {
    let sandbox = FuelLimitedSandbox::new(SandboxPolicy {
        max_fuel: 500_000,
        max_memory_bytes: 8 * 1024 * 1024,
    });
    let (img, sb_report) = parse_image_sandboxed(&sandbox, bytes, raw_fallback_wh)?;
    let mut fp = encode_vision_patches(&img)?;
    fp.sandbox = sb_report;
    // Probe organ planes inside sandbox (self-dot) to prove fuel accounting.
    let _ = sandbox.execute_ternary_probe(&fp.planes, &fp.planes)?;
    Ok(fp)
}

/// Writes a tiny synthetic PGM for tests (8×8 or tiled multiples).
pub fn write_pgm_pattern(path: &std::path::Path, kind: &str, tiles: usize) -> Result<(), VisionOrganError> {
    let n = (tiles.max(1)) * VISION_PATCH;
    let mut luma = vec![0u8; n * n];
    for y in 0..n {
        for x in 0..n {
            let v = match kind {
                "cross" => {
                    if (x == n / 2 || y == n / 2) || (x == n / 2 - 1 || y == n / 2 - 1) {
                        255
                    } else {
                        0
                    }
                }
                "hbar" => {
                    if y % VISION_PATCH < 3 {
                        255
                    } else {
                        0
                    }
                }
                "vbar" => {
                    if x % VISION_PATCH < 3 {
                        255
                    } else {
                        0
                    }
                }
                "diag" => {
                    if x == y || x + y == n - 1 {
                        255
                    } else {
                        0
                    }
                }
                "circle" => {
                    let cx = (n / 2) as f32;
                    let cy = (n / 2) as f32;
                    let r = (n as f32) * 0.28;
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    if (dx * dx + dy * dy).sqrt() <= r {
                        220
                    } else {
                        20
                    }
                }
                _ => ((x * 13 + y * 7) % 256) as u8,
            };
            luma[y * n + x] = v;
        }
    }
    let header = format!("P5\n{n} {n}\n255\n");
    let mut out = header.into_bytes();
    out.extend_from_slice(&luma);
    std::fs::write(path, out).map_err(|e| VisionOrganError::Image(e.to_string()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_cross_pgm() {
        let dir = std::env::temp_dir().join(format!("vortex_vision_unit_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("cross.pgm");
        write_pgm_pattern(&path, "diag", 1).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let fp = ingest_vision_bytes(&bytes, None).unwrap();
        assert_eq!(fp.planes.len(), 1);
        assert_eq!(fp.label_hint, "diagonal_cross_x");
    }

    #[test]
    fn structural_labels_cross_vs_ring() {
        // Exact combat fixtures from Milestone 15/16 (ASCII P2).
        let cross = b"P2\n8 8\n255\n\
255 0 0 0 0 0 0 255\n\
0 255 0 0 0 0 255 0\n\
0 0 255 0 0 255 0 0\n\
0 0 0 255 255 0 0 0\n\
0 0 0 255 255 0 0 0\n\
0 0 255 0 0 255 0 0\n\
0 255 0 0 0 0 255 0\n\
255 0 0 0 0 0 0 255\n";
        let ring = b"P2\n8 8\n255\n\
0 255 255 255 255 255 255 0\n\
255 0 0 0 0 0 0 255\n\
255 0 0 0 0 0 0 255\n\
255 0 0 0 0 0 0 255\n\
255 0 0 0 0 0 0 255\n\
255 0 0 0 0 0 0 255\n\
255 0 0 0 0 0 0 255\n\
0 255 255 255 255 255 255 0\n";
        let fa = ingest_vision_bytes(cross, None).unwrap();
        let fb = ingest_vision_bytes(ring, None).unwrap();
        assert_eq!(fa.label_hint, "diagonal_cross_x");
        assert_eq!(fb.label_hint, "hollow_ring_loop");
        let pa = CrossModalProjector::project(&fa.planes, &fa.label_hint, 64, 256).unwrap();
        let pb = CrossModalProjector::project(&fb.planes, &fb.label_hint, 64, 256).unwrap();
        let ca = pa.conditioned_rust_scaffold("pub fn route_topology");
        let cb = pb.conditioned_rust_scaffold("pub fn route_topology");
        assert!(ca.contains("x ^ y") || ca.contains("diagonal"));
        assert!(cb.contains("on_rim") || cb.contains("hollow"));
        assert_ne!(ca, cb);
    }

    #[test]
    fn cross_modal_projector_differs_by_pattern() {
        let dir = std::env::temp_dir().join(format!("vortex_vision_xmodal_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let a = dir.join("a.pgm");
        let b = dir.join("b.pgm");
        write_pgm_pattern(&a, "diag", 1).unwrap();
        write_pgm_pattern(&b, "circle", 1).unwrap();
        let fa = ingest_vision_bytes(&std::fs::read(&a).unwrap(), None).unwrap();
        let fb = ingest_vision_bytes(&std::fs::read(&b).unwrap(), None).unwrap();
        let pa = CrossModalProjector::project(&fa.planes, &fa.label_hint, 64, 256).unwrap();
        let pb = CrossModalProjector::project(&fb.planes, &fb.label_hint, 64, 256).unwrap();
        assert_ne!(pa.fingerprint_u64, pb.fingerprint_u64);
        assert_ne!(
            pa.conditioned_rust_scaffold("pub fn route_topology"),
            pb.conditioned_rust_scaffold("pub fn route_topology")
        );
    }
}
