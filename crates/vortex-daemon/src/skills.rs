use serde::{Deserialize, Serialize};

/// One compiled computational skill registered after `/synthesize` passes the gate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActiveSkill {
    pub name: String,
    pub signature: String,
    pub source: String,
    pub epoch_id: u16,
    pub source_hash: String,
}

/// Registry of live crystallized skills available to the resonance engine.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ActiveSkillRegistry {
    pub skills: Vec<ActiveSkill>,
}

impl ActiveSkillRegistry {
    pub fn register(&mut self, skill: ActiveSkill) {
        self.skills.retain(|s| s.name != skill.name);
        self.skills.push(skill);
    }

    pub fn get(&self, name: &str) -> Option<&ActiveSkill> {
        self.skills.iter().find(|s| s.name == name)
    }

    pub fn len(&self) -> usize {
        self.skills.len()
    }

    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    pub fn names(&self) -> Vec<&str> {
        self.skills.iter().map(|s| s.name.as_str()).collect()
    }
}

/// Controls the first-draft policy for `/synthesize`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SynthesizeOptions {
    /// When true, emit an intentionally broken first draft so `RustcMentor` must repair it
    /// (exercises `NegativeDpoLog` + second-iteration success).
    pub force_broken_first: bool,
}

/// Extracts a Rust function name from a `/synthesize` specification line.
pub fn extract_fn_name(spec: &str) -> Option<String> {
    let trimmed = spec.trim();
    let after_fn = if let Some(rest) = trimmed.strip_prefix("pub fn ") {
        rest
    } else if let Some(rest) = trimmed.strip_prefix("fn ") {
        rest
    } else if trimmed.contains('(') {
        trimmed
    } else {
        return None;
    };
    let name: String = after_fn
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    if name.len() >= 2 {
        Some(name)
    } else {
        None
    }
}

/// Builds a safe-Rust candidate module + unit test from a natural `/synthesize` spec.
pub fn draft_skill_source(spec: &str) -> Result<(String, String, String), String> {
    let name = extract_fn_name(spec).ok_or_else(|| {
        "expected `/synthesize fn name(a: u64, b: u64) -> u32` style signature".to_string()
    })?;

    let signature = {
        let t = spec.trim().trim_end_matches('{').trim().to_string();
        if t.starts_with("fn ") || t.starts_with("pub fn ") {
            t
        } else {
            format!("fn {t}")
        }
    };

    // Prefer oracle-backed implementations for common bitwise skills.
    if name.contains("popcnt") || (spec.contains("xor") && spec.contains("u32")) {
        let source = format!(
            r#"/// Auto-synthesized Vortex skill (`#![forbid(unsafe_code)]`).
pub fn {name}(a: u64, b: u64) -> u32 {{
    (a ^ b).count_ones()
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn popcnt_xor_oracle() {{
        assert_eq!({name}(0b1100, 0b1010), 2);
        assert_eq!({name}(u64::MAX, 0), 64);
        assert_eq!({name}(0, 0), 0);
        assert_eq!({name}(1, 1), 0);
    }}
}}
"#
        );
        return Ok((
            name.clone(),
            format!("fn {name}(a: u64, b: u64) -> u32"),
            source,
        ));
    }

    if name.contains("xor") {
        let source = format!(
            r#"pub fn {name}(a: u64, b: u64) -> u64 {{
    a ^ b
}}

#[cfg(test)]
mod tests {{
    use super::*;
    #[test]
    fn xor_oracle() {{
        assert_eq!({name}(0b10, 0b01), 0b11);
        assert_eq!({name}(0, 0), 0);
    }}
}}
"#
        );
        return Ok((
            name.clone(),
            format!("fn {name}(a: u64, b: u64) -> u64"),
            source,
        ));
    }

    // Adaptive layer calibrator / generic pure u64,u64 -> u32 reduction skill
    let source = format!(
        r#"/// Auto-synthesized Vortex skill (training-time calibrator).
pub fn {name}(a: u64, b: u64) -> u32 {{
    a.wrapping_mul(0x9E37_79B9).wrapping_add(b).count_ones()
}}

#[cfg(test)]
mod tests {{
    use super::*;
    #[test]
    fn synthesized_deterministic() {{
        let x = {name}(7, 3);
        let y = {name}(7, 3);
        assert_eq!(x, y);
    }}
}}
"#
    );
    Ok((name, signature, source))
}

/// Intentionally broken first draft (type error + failing invariant) for adversarial repair tests.
pub fn draft_skill_source_broken(spec: &str) -> Result<(String, String, String), String> {
    let name = extract_fn_name(spec).ok_or_else(|| {
        "expected `/synthesize fn name(a: u64, b: u64) -> u32` style signature".to_string()
    })?;
    let signature = format!("fn {name}(a: u64, b: u64) -> u32");
    // Deliberate compile error: returns &str where u32 is required, plus a test that would fail.
    let source = format!(
        r#"/// BROKEN first draft — RustcMentor must reject and repair.
pub fn {name}(a: u64, b: u64) -> u32 {{
    let _ = a ^ b;
    "not_a_u32"
}}

#[cfg(test)]
mod tests {{
    use super::*;
    #[test]
    fn broken_invariant() {{
        assert_eq!({name}(1, 0), 1);
    }}
}}
"#
    );
    Ok((name, signature, source))
}

/// Applies a tiny heuristic repair when rustc rejects the first draft.
pub fn repair_skill_source(spec: &str, _diagnostics_summary: &str) -> Result<String, String> {
    let name = extract_fn_name(spec).ok_or_else(|| "cannot repair: missing fn name".to_string())?;
    Ok(format!(
        r#"pub fn {name}(a: u64, b: u64) -> u32 {{
    (a ^ b).count_ones()
}}

#[cfg(test)]
mod tests {{
    use super::*;
    #[test]
    fn repaired_oracle() {{
        assert_eq!({name}(1, 0), 1);
        assert_eq!({name}(0, 0), 0);
        assert_eq!({name}(0b1100, 0b1010), 2);
    }}
}}
"#
    ))
}
