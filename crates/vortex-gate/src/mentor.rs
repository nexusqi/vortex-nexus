use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{MutationException, RustcDiagnostic};

/// Failure record persisted to the negative DPO archive whenever `rustc` rejects a candidate.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NegativeDpoRecord {
    pub module_name: String,
    pub source_hash: String,
    pub diagnostics: Vec<RustcDiagnostic>,
}

/// Programmatic `rustc` Darwinian mentor wrapping `cargo check --message-format=json`.
pub struct RustcMentor {
    sandbox_dir: PathBuf,
    negative_dpo_log: Vec<NegativeDpoRecord>,
}

impl RustcMentor {
    pub fn new(sandbox_dir: impl Into<PathBuf>) -> Self {
        Self {
            sandbox_dir: sandbox_dir.into(),
            negative_dpo_log: Vec::new(),
        }
    }

    #[inline]
    pub fn negative_dpo_log(&self) -> &[NegativeDpoRecord] {
        &self.negative_dpo_log
    }

    pub fn restore_negative_dpo_log(&mut self, records: Vec<NegativeDpoRecord>) {
        self.negative_dpo_log = records;
    }

    /// Writes `candidate_source` into a standalone isolated sandbox Cargo crate (`lib.rs`)
    /// with `#![forbid(unsafe_code)]` enforced, runs `cargo check --message-format=json`,
    /// parses compiler diagnostics, and archives failures into `negative_dpo_log`.
    pub fn verify_candidate_module(
        &mut self,
        module_name: &str,
        candidate_source: &str,
    ) -> Result<Vec<RustcDiagnostic>, MutationException> {
        if candidate_source.contains("unsafe") {
            // Fast pre-check before spawning rustc; rustc also enforces `#![forbid(unsafe_code)]`.
            let non_comment_unsafe = candidate_source
                .lines()
                .map(|line| line.split("//").next().unwrap_or(""))
                .any(|code| contains_unsafe_token(code));
            if non_comment_unsafe {
                return Err(MutationException::ForbiddenUnsafeCode {
                    module_name: module_name.to_string(),
                });
            }
        }

        let crate_dir = self.sandbox_dir.join(sanitize_crate_name(module_name));
        let src_dir = crate_dir.join("src");
        fs::create_dir_all(&src_dir).map_err(|e| MutationException::StageRejected {
            stage: 2,
            name: "rustc_mentor_io".into(),
            detail: e.to_string(),
        })?;

        let cargo_toml = format!(
            "[package]\nname = \"{}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[workspace]\n",
            sanitize_crate_name(module_name)
        );
        fs::write(crate_dir.join("Cargo.toml"), cargo_toml).map_err(|e| {
            MutationException::StageRejected {
                stage: 2,
                name: "rustc_mentor_io".into(),
                detail: e.to_string(),
            }
        })?;

        let wrapped_src = format!("#![forbid(unsafe_code)]\n\n{candidate_source}\n");
        fs::write(src_dir.join("lib.rs"), &wrapped_src).map_err(|e| {
            MutationException::StageRejected {
                stage: 2,
                name: "rustc_mentor_io".into(),
                detail: e.to_string(),
            }
        })?;

        let target_dir = self.sandbox_dir.join("shared-target");
        let output = Command::new("cargo")
            .arg("check")
            .arg("--message-format=json")
            .arg("--offline")
            .env("CARGO_TARGET_DIR", &target_dir)
            .current_dir(&crate_dir)
            .output()
            .or_else(|_| {
                Command::new("cargo")
                    .arg("check")
                    .arg("--message-format=json")
                    .env("CARGO_TARGET_DIR", &target_dir)
                    .current_dir(&crate_dir)
                    .output()
            })
            .map_err(|e| MutationException::StageRejected {
                stage: 2,
                name: "cargo_check_spawn".into(),
                detail: e.to_string(),
            })?;

        let stdout_str = String::from_utf8_lossy(&output.stdout);
        let diagnostics = parse_cargo_json_diagnostics(&stdout_str);

        if !output.status.success() {
            let error_diags: Vec<RustcDiagnostic> = diagnostics
                .into_iter()
                .filter(|d| d.level == "error")
                .collect();
            let err_count = error_diags.len().max(1);
            let source_hash = blake3::hash(wrapped_src.as_bytes()).to_hex().to_string();

            self.negative_dpo_log.push(NegativeDpoRecord {
                module_name: module_name.to_string(),
                source_hash,
                diagnostics: error_diags.clone(),
            });

            return Err(MutationException::RustcCheckFailed {
                error_count: err_count,
                diagnostics: error_diags,
            });
        }

        Ok(diagnostics)
    }

    pub fn sandbox_dir(&self) -> &Path {
        &self.sandbox_dir
    }

    /// Like [`Self::verify_candidate_module`], then runs `cargo test --message-format=json --lib`
    /// so synthesized skills must pass their generated unit tests.
    pub fn verify_candidate_module_with_tests(
        &mut self,
        module_name: &str,
        candidate_source: &str,
    ) -> Result<Vec<RustcDiagnostic>, MutationException> {
        let mut diags = self.verify_candidate_module(module_name, candidate_source)?;
        let crate_dir = self.sandbox_dir.join(sanitize_crate_name(module_name));
        let target_dir = self.sandbox_dir.join("shared-target");
        let output = Command::new("cargo")
            .arg("test")
            .arg("--message-format=json")
            .arg("--lib")
            .arg("--offline")
            .env("CARGO_TARGET_DIR", &target_dir)
            .current_dir(&crate_dir)
            .output()
            .or_else(|_| {
                Command::new("cargo")
                    .arg("test")
                    .arg("--message-format=json")
                    .arg("--lib")
                    .env("CARGO_TARGET_DIR", &target_dir)
                    .current_dir(&crate_dir)
                    .output()
            })
            .map_err(|e| MutationException::StageRejected {
                stage: 2,
                name: "cargo_test_spawn".into(),
                detail: e.to_string(),
            })?;

        let stdout_str = String::from_utf8_lossy(&output.stdout);
        let test_diags = parse_cargo_json_diagnostics(&stdout_str);
        diags.extend(test_diags.iter().cloned());

        if !output.status.success() {
            let error_diags: Vec<RustcDiagnostic> = test_diags
                .into_iter()
                .filter(|d| d.level == "error")
                .collect();
            let stderr = String::from_utf8_lossy(&output.stderr);
            let mut all_errs = error_diags;
            if all_errs.is_empty() {
                all_errs.push(RustcDiagnostic {
                    level: "error".into(),
                    code: None,
                    message: format!("cargo test failed: {stderr}"),
                    file: None,
                    line_start: None,
                    column_start: None,
                    rendered: Some(stderr.to_string()),
                });
            }
            let source_hash = blake3::hash(
                format!("#![forbid(unsafe_code)]\n\n{candidate_source}\n").as_bytes(),
            )
            .to_hex()
            .to_string();
            self.negative_dpo_log.push(NegativeDpoRecord {
                module_name: module_name.to_string(),
                source_hash,
                diagnostics: all_errs.clone(),
            });
            return Err(MutationException::RustcCheckFailed {
                error_count: all_errs.len().max(1),
                diagnostics: all_errs,
            });
        }
        Ok(diags)
    }
}

/// Parses newline-delimited JSON output from `cargo check --message-format=json`.
pub fn parse_cargo_json_diagnostics(json_lines: &str) -> Vec<RustcDiagnostic> {
    let mut out = Vec::new();
    for line in json_lines.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if val.get("reason").and_then(Value::as_str) != Some("compiler-message") {
            continue;
        }
        let Some(msg) = val.get("message") else {
            continue;
        };
        let level = msg
            .get("level")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let code = msg
            .get("code")
            .and_then(|c| c.get("code"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let message = msg
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let rendered = msg
            .get("rendered")
            .and_then(Value::as_str)
            .map(str::to_string);

        let primary_span = msg
            .get("spans")
            .and_then(Value::as_array)
            .and_then(|arr| {
                arr.iter()
                    .find(|s| s.get("is_primary").and_then(Value::as_bool) == Some(true))
                    .or_else(|| arr.first())
            });

        let file = primary_span
            .and_then(|s| s.get("file_name"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let line_start = primary_span
            .and_then(|s| s.get("line_start"))
            .and_then(Value::as_u64)
            .map(|n| n as u32);
        let column_start = primary_span
            .and_then(|s| s.get("column_start"))
            .and_then(Value::as_u64)
            .map(|n| n as u32);

        out.push(RustcDiagnostic {
            level,
            code,
            message,
            file,
            line_start,
            column_start,
            rendered,
        });
    }
    out
}

fn contains_unsafe_token(code: &str) -> bool {
    code.split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|tok| tok == "unsafe")
}

fn sanitize_crate_name(raw: &str) -> String {
    let mut s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() || s.starts_with(|c: char| c.is_ascii_digit()) {
        s.insert_str(0, "vortex_cand_");
    }
    s
}
