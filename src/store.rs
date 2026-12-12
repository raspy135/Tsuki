//! Versioned Overlay Store, Automated Eval Gate, Atomic Promote/Rollback & Morning Report (`store.rs`).
//!
//! Layout under `C:\Users\raspb\git\tsuki\overlays\`:
//!   overlays/
//!     active.json                       # Atomic pointer + full promotion history
//!     current/overlay.safetensors       # Always points to the currently promoted overlay
//!     <version_id>/
//!       overlay.safetensors
//!       summary.json                    # Optional Dream summary JSON
//!       manifest.json                   # Gate verdict, KL, surrogate, parent version, note
//!       report.md                       # Human-readable morning report
//!   reports/
//!     <version_id>.md                   # Copy of the morning report for quick review

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VersionEntry {
    pub version_id: String,
    pub timestamp_utc: String,
    pub overlay_path: String,
    pub parent_version: Option<String>,
    pub verdict: String, // "PROMOTED" | "REJECTED" | "MANUAL"
    pub gate_reason: String,
    pub best_tau: Option<f64>,
    pub best_surr: Option<f64>,
    pub canary_kl: Option<f64>,
    pub bf16_within_kl: Option<bool>,
    pub note: String,
    /// What the gate checked for this version. Absent in entries written by older versions.
    #[serde(default)]
    pub checks: Vec<GateCheck>,
}

/// One gate check and what happened to it. A check that could not run is `skipped`; it is
/// never reported as passed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GateCheck {
    pub name: String,
    /// `passed`, `failed` or `skipped`
    pub status: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ActiveStoreState {
    pub current_version: Option<String>,
    pub current_overlay: Option<String>,
    pub updated_utc: String,
    pub history: Vec<VersionEntry>,
}

#[derive(Debug, Clone)]
pub struct GateConfig {
    pub overlays_root: PathBuf,
    pub reports_dir: PathBuf,
    pub skills_dir: PathBuf,
    pub max_regression: f64,
    pub max_keep_versions: usize,
    pub force: bool,
    pub note: String,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            overlays_root: PathBuf::from("overlays"),
            reports_dir: PathBuf::from("reports"),
            skills_dir: PathBuf::from("skills"),
            max_regression: 0.005,
            max_keep_versions: 14,
            force: false,
            note: String::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GateVerdict {
    pub passed: bool,
    pub reason: String,
    pub best_tau: Option<f64>,
    pub best_surr: Option<f64>,
    pub canary_kl: Option<f64>,
    pub bf16_within_kl: Option<bool>,
    pub block_lines: Vec<String>,
    pub checks: Vec<GateCheck>,
}

/// Zero-dependency UTC timestamp formatting (`YYYY-MM-DD_HHMMSS` and ISO-8601).
pub fn utc_now_strings() -> (String, String) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Civil date from Unix days (Howard Hinnant's algorithm)
    let z = (secs / 86400) as i64 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if m <= 2 { y + 1 } else { y };
    let rem = secs % 86400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    (
        format!("{yr:04}-{m:02}-{d:02}_{hh:02}{mm:02}{ss:02}"),
        format!("{yr:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z"),
    )
}

/// Held while the store is read, changed and written back, so two `tsuki` processes (a nightly
/// promotion and a manual one, say) cannot both start from the same `active.json`.
struct StoreLock {
    path: PathBuf,
}

impl StoreLock {
    fn acquire(overlays_root: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        fs::create_dir_all(overlays_root)?;
        let path = overlays_root.join("store.lock");
        let t0 = Instant::now();
        loop {
            match fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut f) => {
                    let _ = writeln!(f, "{}", std::process::id());
                    return Ok(Self { path });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    // A promotion takes seconds: a lock this old was left by a process that died.
                    let stale = fs::metadata(&path)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| t.elapsed().ok())
                        .map_or(false, |d| d > Duration::from_secs(300));
                    if stale {
                        let _ = fs::remove_file(&path);
                        continue;
                    }
                    if t0.elapsed() > Duration::from_secs(60) {
                        return Err(format!(
                            "The overlay store is in use by another tsuki process ({}). Remove that file if no other tsuki is running.",
                            path.display()
                        )
                        .into());
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
}

impl Drop for StoreLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Creates a new, empty directory for a version. The time-based id has one-second precision,
/// so a second promotion in the same second gets a suffix instead of the first one's directory.
fn create_version_dir(overlays_root: &Path, base_id: &str) -> Result<(String, PathBuf), Box<dyn std::error::Error>> {
    fs::create_dir_all(overlays_root)?;
    for n in 1..=999 {
        let id = if n == 1 { base_id.to_string() } else { format!("{base_id}-{n}") };
        let dir = overlays_root.join(&id);
        match fs::create_dir(&dir) {
            Ok(()) => return Ok((id, dir)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Err(format!("Could not create a version directory for {base_id} under {}", overlays_root.display()).into())
}

fn is_promoted(e: &VersionEntry) -> bool {
    e.verdict == "PROMOTED" || e.verdict == "MANUAL"
}

fn load_state(overlays_root: &Path) -> ActiveStoreState {
    let p = overlays_root.join("active.json");
    fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_state_atomic(overlays_root: &Path, state: &ActiveStoreState) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(overlays_root)?;
    let tmp = overlays_root.join("active.json.tmp");
    let dst = overlays_root.join("active.json");
    fs::write(&tmp, serde_json::to_string_pretty(state)?)?;
    fs::rename(&tmp, &dst)?;
    Ok(())
}

fn atomic_copy_overlay(src: &Path, current_dir: &Path) -> Result<PathBuf, Box<dyn std::error::Error>> {
    fs::create_dir_all(current_dir)?;
    let tmp = current_dir.join("overlay.safetensors.tmp");
    let dst = current_dir.join("overlay.safetensors");
    fs::copy(src, &tmp)?;
    if dst.exists() {
        let _ = fs::remove_file(&dst);
    }
    fs::rename(&tmp, &dst)?;
    Ok(dst)
}

/// Computes pass rate & loop count from a `tsuki collect` / `eval` JSONL file if provided.
fn score_eval_jsonl(path: &Path) -> Option<(f64, usize, usize)> {
    let text = fs::read_to_string(path).ok()?;
    let mut pass = 0usize;
    let mut total = 0usize;
    let mut loops = 0usize;
    for line in text.lines() {
        let Ok(v) = serde_json::from_str::<Value>(line) else { continue };
        if let Some(arr) = v.get("samples").or_else(|| v.get("rollouts")).and_then(|x| x.as_array()) {
            for s in arr {
                total += 1;
                if s.get("passed").and_then(|x| x.as_bool()).unwrap_or(false) {
                    pass += 1;
                }
                if s.get("reason")
                    .and_then(|x| x.as_str())
                    .map(|r| r.to_ascii_lowercase().contains("loop"))
                    .unwrap_or(false)
                {
                    loops += 1;
                }
            }
        }
    }
    if total == 0 {
        None
    } else {
        Some((pass as f64 / total as f64, total, loops))
    }
}

/// Evaluates all safety gates on a candidate overlay + optional dream summary JSON & held-out eval JSONLs.
pub fn evaluate_gate(
    overlay_path: &Path,
    summary_json: Option<&Path>,
    base_eval_jsonl: Option<&Path>,
    cand_eval_jsonl: Option<&Path>,
    cfg: &GateConfig,
) -> GateVerdict {
    let mut checks: Vec<GateCheck> = Vec::new();
    let mut add = |name: &str, status: &str, detail: String| {
        checks.push(GateCheck { name: name.into(), status: status.into(), detail });
    };

    if !overlay_path.exists() {
        let reason = format!("Overlay file does not exist: {}", overlay_path.display());
        add("Overlay file", "failed", reason.clone());
        return GateVerdict {
            passed: false,
            reason,
            best_tau: None,
            best_surr: None,
            canary_kl: None,
            bf16_within_kl: None,
            block_lines: Vec::new(),
            checks,
        };
    }

    let mut best_tau = None;
    let mut best_surr = None;
    let mut canary_kl = None;
    let mut bf16_within_kl = None;
    let mut block_lines = Vec::new();

    // The dream's own summary: named on the command line, or found beside the overlay
    // (`tsuki_rust_summary.json` or `summary.json`).
    let inferred_summary = overlay_path.parent().and_then(|p| {
        let a = p.join("tsuki_rust_summary.json");
        if a.exists() {
            Some(a)
        } else {
            let b = p.join("summary.json");
            if b.exists() { Some(b) } else { None }
        }
    });
    let sum_path = summary_json.map(|p| p.to_path_buf()).or(inferred_summary);

    // Without a readable summary nothing is known about how the overlay was made, so that is a
    // failure (only `--force` promotes such an overlay), not a set of checks that quietly pass.
    let summary: Option<Value> = match &sum_path {
        Some(sp) => {
            let parsed = fs::read_to_string(sp)
                .map_err(|e| e.to_string())
                .and_then(|raw| serde_json::from_str::<Value>(&raw).map_err(|e| e.to_string()));
            match parsed {
                Ok(v) => {
                    add("Dream summary", "passed", format!("read {}", sp.display()));
                    Some(v)
                }
                Err(e) => {
                    add("Dream summary", "failed", format!("{} could not be read: {e}", sp.display()));
                    None
                }
            }
        }
        None => {
            add(
                "Dream summary",
                "failed",
                "no summary.json beside the overlay, so the dream's own checks are unknown".into(),
            );
            None
        }
    };

    match &summary {
        Some(v) => {
            best_tau = v.get("best_tau").and_then(|x| x.as_f64());
            best_surr = v.get("best_surr").and_then(|x| x.as_f64());
            canary_kl = v.get("canary_k3_kl").and_then(|x| x.as_f64());
            bf16_within_kl = v
                .get("audit_bf16_bake")
                .and_then(|b| b.get("within_kl"))
                .and_then(|x| x.as_bool());

            match best_tau {
                Some(t) if t > 0.0 => add("KL-safe step found", "passed", format!("tau = {t:.3}")),
                Some(_) => add("KL-safe step found", "failed", "best_tau == 0 (no valid KL-safe step found)".into()),
                None => add("KL-safe step found", "failed", "the summary has no best_tau".into()),
            }
            match best_surr {
                Some(g) if g > 0.0 => add("Gain on the training episodes", "passed", format!("{g:+.6}")),
                other => add("Gain on the training episodes", "failed", format!("best_surr <= 0 ({other:?})")),
            }
            match bf16_within_kl {
                Some(true) => add("BF16 serve-time audit", "passed", "within the Canary KL budget".into()),
                Some(false) => add(
                    "BF16 serve-time audit",
                    "failed",
                    "BF16-baked serve-time audit exceeded Canary KL budget".into(),
                ),
                None => add("BF16 serve-time audit", "skipped", "the dream wrote no BF16 serve-time audit".into()),
            }
            if let Some(blks) = v.get("blocks").and_then(|x| x.as_array()) {
                for b in blks {
                    let name = b.get("block").and_then(|x| x.as_str()).unwrap_or("?");
                    let share = b.get("kl_share_pct").and_then(|x| x.as_f64()).unwrap_or(0.0);
                    let snr = b.get("fisher_snr").and_then(|x| x.as_f64()).unwrap_or(0.0);
                    let sc = b.get("final_scale").and_then(|x| x.as_f64()).unwrap_or(0.0);
                    block_lines.push(format!(
                        "| `{name}` | {share:5.1}% | {snr:+.4} | {sc:.4} |"
                    ));
                }
            }
        }
        None => {
            for name in ["KL-safe step found", "Gain on the training episodes", "BF16 serve-time audit"] {
                add(name, "skipped", "no readable dream summary".into());
            }
        }
    }

    // Held-out regression gate (never promote a model that regresses on held-out tasks!). It runs
    // only when both result files are given; the nightly cycle gives none, and says so.
    match (base_eval_jsonl, cand_eval_jsonl) {
        (Some(bp), Some(cp)) => match (score_eval_jsonl(bp), score_eval_jsonl(cp)) {
            (Some((b_rate, b_n, b_loops)), Some((c_rate, c_n, c_loops))) => {
                let diff = c_rate - b_rate;
                let numbers = format!(
                    "cand={:.1}% ({c_n}) vs base={:.1}% ({b_n}) (diff={:+.2}%, limit -{:.2}%)",
                    c_rate * 100.0,
                    b_rate * 100.0,
                    diff * 100.0,
                    cfg.max_regression * 100.0
                );
                if diff < -cfg.max_regression {
                    add("Held-out regression", "failed", format!("Held-out regression: {numbers}"));
                } else {
                    add("Held-out regression", "passed", numbers);
                }
                if c_loops > b_loops {
                    add(
                        "Held-out loops",
                        "failed",
                        format!("Loop regression: cand loops={c_loops} > base loops={b_loops}"),
                    );
                } else {
                    add("Held-out loops", "passed", format!("cand loops={c_loops}, base loops={b_loops}"));
                }
            }
            _ => add(
                "Held-out regression",
                "failed",
                "Could not parse held-out eval JSONL for regression gate".into(),
            ),
        },
        (None, None) => add("Held-out regression", "skipped", "no held-out results were given".into()),
        _ => add(
            "Held-out regression",
            "failed",
            "needs both the base and the candidate held-out results; only one was given".into(),
        ),
    }

    let names = |status: &str| -> Vec<String> {
        checks.iter().filter(|c| c.status == status).map(|c| c.name.to_lowercase()).collect()
    };
    let failures: Vec<String> = checks.iter().filter(|c| c.status == "failed").map(|c| c.detail.clone()).collect();
    let passed = cfg.force || failures.is_empty();
    let reason = if failures.is_empty() {
        let skipped = names("skipped");
        if skipped.is_empty() {
            format!("Passed: {}", names("passed").join(", "))
        } else {
            format!("Passed: {}. Not checked: {}", names("passed").join(", "), skipped.join(", "))
        }
    } else if cfg.force {
        format!("FORCED promote despite: {}", failures.join("; "))
    } else {
        failures.join("; ")
    };

    GateVerdict {
        passed,
        reason,
        best_tau,
        best_surr,
        canary_kl,
        bf16_within_kl,
        block_lines,
        checks,
    }
}

/// Promotes (or records rejection of) a candidate overlay into the versioned store and writes a Morning Report.
pub fn promote_candidate(
    candidate_overlay: &Path,
    summary_json: Option<&Path>,
    base_eval_jsonl: Option<&Path>,
    cand_eval_jsonl: Option<&Path>,
    cfg: &GateConfig,
) -> Result<VersionEntry, Box<dyn std::error::Error>> {
    // Paths recorded in the store are absolute, so they mean the same from any working directory
    // (and to the server, which is told where the active overlay is).
    let cfg = &GateConfig {
        overlays_root: std::path::absolute(&cfg.overlays_root).unwrap_or_else(|_| cfg.overlays_root.clone()),
        ..cfg.clone()
    };
    let _lock = StoreLock::acquire(&cfg.overlays_root)?;
    let (base_id, iso_utc) = utc_now_strings();
    let mut state = load_state(&cfg.overlays_root);
    // The version that is active right now: `tsuki rollback` from the new version returns to it.
    let parent_ver = state.current_version.clone();

    let verdict = evaluate_gate(
        candidate_overlay,
        summary_json,
        base_eval_jsonl,
        cand_eval_jsonl,
        cfg,
    );

    let (ver_id, ver_dir) = create_version_dir(&cfg.overlays_root, &base_id)?;
    let stored_overlay = ver_dir.join("overlay.safetensors");
    if candidate_overlay.exists() {
        fs::copy(candidate_overlay, &stored_overlay)?;
    }
    let inferred_summary = candidate_overlay.parent().and_then(|p| {
        let a = p.join("tsuki_rust_summary.json");
        if a.exists() {
            Some(a)
        } else {
            let b = p.join("summary.json");
            if b.exists() { Some(b) } else { None }
        }
    });
    if let Some(sp) = summary_json.map(|p| p.to_path_buf()).or(inferred_summary) {
        let _ = fs::copy(&sp, ver_dir.join("summary.json"));
    }

    let status_str = if verdict.passed {
        if cfg.force { "MANUAL" } else { "PROMOTED" }
    } else {
        "REJECTED"
    };

    let entry = VersionEntry {
        version_id: ver_id.clone(),
        timestamp_utc: iso_utc.clone(),
        overlay_path: stored_overlay.display().to_string(),
        parent_version: parent_ver.clone(),
        verdict: status_str.into(),
        gate_reason: verdict.reason.clone(),
        best_tau: verdict.best_tau,
        best_surr: verdict.best_surr,
        canary_kl: verdict.canary_kl,
        bf16_within_kl: verdict.bf16_within_kl,
        note: cfg.note.clone(),
        checks: verdict.checks.clone(),
    };

    fs::write(
        ver_dir.join("manifest.json"),
        serde_json::to_string_pretty(&entry)?,
    )?;

    // Write human-readable morning report
    let skill_count = fs::read_to_string(cfg.skills_dir.join("distilled_skills.jsonl"))
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0);
    let mut rep = String::new();
    rep.push_str(&format!("# Tsuki Morning Report — `{ver_id}`\n\n"));
    rep.push_str(&format!("- **Timestamp (UTC)**: `{iso_utc}`\n"));
    rep.push_str(&format!("- **Verdict**: **{status_str}**\n"));
    rep.push_str(&format!("- **Gate Reason**: {}\n", verdict.reason));
    rep.push_str(&format!(
        "- **Parent Version**: `{}`\n",
        parent_ver.as_deref().unwrap_or("base")
    ));
    if let Some(t) = verdict.best_tau {
        rep.push_str(&format!("- **Selected tau**: `{t:.2}`\n"));
    }
    if let Some(s) = verdict.best_surr {
        rep.push_str(&format!("- **Surrogate / KL Gain**: `{s:+.6}`\n"));
    }
    if let Some(k) = verdict.canary_kl {
        rep.push_str(&format!("- **Canary KL**: `{k:.6}` (BF16 within_kl: `{:?}`)\n", verdict.bf16_within_kl));
    }
    rep.push_str(&format!("- **Distilled Skills Library**: `{skill_count}` skills\n"));
    if !cfg.note.is_empty() {
        rep.push_str(&format!("- **Note**: {}\n", cfg.note));
    }
    if !verdict.checks.is_empty() {
        rep.push_str("\n## What Was Checked\n\n");
        rep.push_str("| Check | Result | Detail |\n");
        rep.push_str("| :--- | :--- | :--- |\n");
        for c in &verdict.checks {
            rep.push_str(&format!("| {} | **{}** | {} |\n", c.name, c.status, c.detail.replace('|', "/")));
        }
    }
    if !verdict.block_lines.is_empty() {
        rep.push_str("\n## Full-48L Depth Allocation\n\n");
        rep.push_str("| Depth Block | KL Share | Fisher SNR | Final Scale |\n");
        rep.push_str("| :--- | ---: | ---: | ---: |\n");
        for l in &verdict.block_lines {
            rep.push_str(l);
            rep.push('\n');
        }
    }
    rep.push_str("\n## Rollback\n\n```powershell\ntsuki rollback\n```\n");

    fs::write(ver_dir.join("report.md"), &rep)?;
    fs::create_dir_all(&cfg.reports_dir)?;
    let report_copy = cfg.reports_dir.join(format!("{ver_id}.md"));
    fs::write(&report_copy, &rep)?;

    if verdict.passed {
        let cur_dir = cfg.overlays_root.join("current");
        let cur_path = atomic_copy_overlay(&stored_overlay, &cur_dir)?;
        state.current_version = Some(ver_id.clone());
        state.current_overlay = Some(cur_path.display().to_string());
        state.updated_utc = iso_utc;
    }
    state.history.push(entry.clone());
    // Auto-rotate old archived overlay directories (keep newest `max_keep_versions`, never deleting active!)
    if cfg.max_keep_versions > 0 && state.history.len() > cfg.max_keep_versions {
        let keep_from = state.history.len() - cfg.max_keep_versions;
        let active_id = state.current_version.clone();
        // The version `tsuki rollback` would restore is kept too, however old it is.
        let rollback_id = active_id.as_deref().and_then(|a| {
            state
                .history
                .iter()
                .rev()
                .find(|e| e.version_id == a && is_promoted(e))
                .and_then(|e| e.parent_version.clone())
        });
        let mut pruned = 0usize;
        for old in &state.history[..keep_from] {
            if active_id.as_deref() == Some(old.version_id.as_str())
                || rollback_id.as_deref() == Some(old.version_id.as_str())
            {
                continue;
            }
            let old_dir = cfg.overlays_root.join(&old.version_id);
            if old_dir.exists() && old_dir.is_dir() {
                if fs::remove_dir_all(&old_dir).is_ok() {
                    pruned += 1;
                }
            }
        }
        if pruned > 0 {
            println!(
                "[tsuki-store] Rotated {} old overlay version(s) (keeping latest {}).",
                pruned, cfg.max_keep_versions
            );
        }
    }
    save_state_atomic(&cfg.overlays_root, &state)?;

    println!(
        "[tsuki-store] {} | version={} | reason={}",
        status_str, ver_id, verdict.reason
    );
    println!("[tsuki-store] Morning report -> {}", report_copy.display());
    if verdict.passed {
        println!(
            "[tsuki-store] Active overlay -> {}",
            cfg.overlays_root.join("current").join("overlay.safetensors").display()
        );
    } else {
        println!("[tsuki-store] Previous active overlay preserved (zero regression).");
    }

    Ok(entry)
}

/// Atomically rolls back `overlays/current/overlay.safetensors` to the version that was active
/// before the current one was promoted (its recorded `parent_version`), or to the base model when
/// the current version was promoted on top of the base.
///
/// The parent is not always the previous entry in the history: after "promote A, promote B,
/// roll back to A, promote C", C's parent is A, and rolling C back must restore A, not B.
pub fn rollback_overlay(overlays_root: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let overlays_root = &std::path::absolute(overlays_root).unwrap_or_else(|_| overlays_root.to_path_buf());
    let _lock = StoreLock::acquire(overlays_root)?;
    let mut state = load_state(overlays_root);
    let cur = state.current_version.clone();
    let Some(cur_id) = cur.clone() else {
        return Err("No active overlay to roll back from: the base model is already active.".into());
    };
    let cur_entry = state
        .history
        .iter()
        .rev()
        .find(|e| e.version_id == cur_id && is_promoted(e))
        .ok_or_else(|| format!("The active version {cur_id} is not in the promotion history."))?;
    let prev: Option<VersionEntry> = match &cur_entry.parent_version {
        None => None,
        Some(pid) => Some(
            state
                .history
                .iter()
                .rev()
                .find(|e| e.version_id == *pid && is_promoted(e))
                .cloned()
                .ok_or_else(|| format!("The version {pid} that was active before {cur_id} is not in the promotion history."))?,
        ),
    };

    let (_, iso_utc) = utc_now_strings();
    let cur_dir = overlays_root.join("current");

    match prev {
        Some(target) => {
            // The archive lives in this store under the version's id; the recorded path is the
            // fallback (a store that was moved still rolls back).
            let in_store = overlays_root.join(&target.version_id).join("overlay.safetensors");
            let src = if in_store.exists() { in_store } else { PathBuf::from(&target.overlay_path) };
            if !src.exists() {
                return Err(format!(
                    "The overlay of version {} is gone ({}); old versions are removed as new ones are kept.",
                    target.version_id,
                    src.display()
                )
                .into());
            }
            let cur_path = atomic_copy_overlay(&src, &cur_dir)?;
            let prev_id = target.version_id.clone();
            state.current_version = Some(prev_id.clone());
            state.current_overlay = Some(cur_path.display().to_string());
            state.updated_utc = iso_utc;
            save_state_atomic(overlays_root, &state)?;
            println!(
                "[tsuki-store] Rolled back: {} -> {} ({})",
                cur.as_deref().unwrap_or("none"),
                prev_id,
                cur_path.display()
            );
        }
        None => {
            // No earlier promoted overlay -> revert cleanly to pure Base model (remove overlays/current/overlay.safetensors)
            let dst = cur_dir.join("overlay.safetensors");
            if dst.exists() {
                let _ = fs::remove_file(&dst);
            }
            state.current_version = None;
            state.current_overlay = None;
            state.updated_utc = iso_utc;
            save_state_atomic(overlays_root, &state)?;
            println!(
                "[tsuki-store] Rolled back from {} -> BASE model (no active overlay).",
                cur.as_deref().unwrap_or("none")
            );
        }
    }
    Ok(())
}

/// Returns the active promoted overlay path if one exists (for `--init-overlay` chaining).
pub fn current_active_overlay(overlays_root: &Path) -> Option<PathBuf> {
    let p = overlays_root.join("current").join("overlay.safetensors");
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

pub fn print_store_status(
    overlays_root: &Path,
    skills_dir: &Path,
    waking_log_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let state = load_state(overlays_root);
    let skill_count = fs::read_to_string(skills_dir.join("distilled_skills.jsonl"))
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0);
    let idle_opt = crate::scheduler::waking_idle_minutes(waking_log_dir);

    println!("=== tsuki status ===");
    println!(
        "  Active overlay : {}",
        state.current_version.as_deref().unwrap_or("BASE (none promoted)")
    );
    if let Some(ref p) = state.current_overlay {
        println!("  Active path    : {p}");
    }
    println!("  Skills library : {} skills ({})", skill_count, skills_dir.display());
    match idle_opt {
        Some(mins) => println!("  Waking logs    : last activity {:.1} min ago", mins),
        None => println!("  Waking logs    : none found in {}", waking_log_dir.display()),
    }
    let n_hist = state.history.len();
    println!("  History        : {n_hist} recorded dream(s)");
    for e in state.history.iter().rev().take(8) {
        let marker = if state.current_version.as_deref() == Some(e.version_id.as_str()) {
            "*"
        } else {
            " "
        };
        println!(
            "  {marker} {} | {:8} | tau={:<4} | surr={:<9} | kl={:<8} | {}",
            e.version_id,
            e.verdict,
            e.best_tau.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()),
            e.best_surr.map(|v| format!("{v:+.6}")).unwrap_or_else(|| "-".into()),
            e.canary_kl.map(|v| format!("{v:.6}")).unwrap_or_else(|| "-".into()),
            e.gate_reason
        );
    }
    let _ = json!({}); // keep serde_json import clean
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static SEQ: AtomicUsize = AtomicUsize::new(0);

    /// A fresh folder under the system temp directory, removed when the test ends.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "tsuki_store_test_{}_{}_{}",
                name,
                std::process::id(),
                SEQ.fetch_add(1, Ordering::SeqCst)
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn cfg(&self) -> GateConfig {
            GateConfig {
                overlays_root: self.0.join("overlays"),
                reports_dir: self.0.join("reports"),
                skills_dir: self.0.join("skills"),
                ..GateConfig::default()
            }
        }

        /// A candidate overlay whose bytes are `content`, with a summary that passes the gate.
        fn candidate(&self, name: &str, content: &str) -> PathBuf {
            let dir = self.0.join("cand").join(name);
            fs::create_dir_all(&dir).unwrap();
            let overlay = dir.join("overlay.safetensors");
            fs::write(&overlay, content).unwrap();
            fs::write(dir.join("summary.json"), GOOD_SUMMARY).unwrap();
            overlay
        }

        fn active_bytes(&self) -> Option<String> {
            fs::read_to_string(self.0.join("overlays").join("current").join("overlay.safetensors")).ok()
        }

        fn active_version(&self) -> Option<String> {
            load_state(&self.0.join("overlays")).current_version
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const GOOD_SUMMARY: &str =
        r#"{"best_tau": 1.0, "best_surr": 0.02, "canary_k3_kl": 0.003, "audit_bf16_bake": {"within_kl": true}}"#;

    fn status_of<'a>(checks: &'a [GateCheck], name: &str) -> &'a str {
        checks
            .iter()
            .find(|c| c.name == name)
            .map(|c| c.status.as_str())
            .unwrap_or_else(|| panic!("no check named {name}"))
    }

    #[test]
    fn rollback_follows_the_recorded_parent() {
        // Promote A, promote B, roll back to A, promote C. Rolling C back must restore A (the
        // version that was active before C), not B (the entry before C in the history).
        let s = Scratch::new("rollback_parent");
        let cfg = s.cfg();
        let a = promote_candidate(&s.candidate("a", "overlay A"), None, None, None, &cfg).unwrap();
        let b = promote_candidate(&s.candidate("b", "overlay B"), None, None, None, &cfg).unwrap();
        assert_eq!(b.parent_version.as_deref(), Some(a.version_id.as_str()));
        assert_eq!(s.active_bytes().as_deref(), Some("overlay B"));

        rollback_overlay(&cfg.overlays_root).unwrap();
        assert_eq!(s.active_version(), Some(a.version_id.clone()));
        assert_eq!(s.active_bytes().as_deref(), Some("overlay A"));

        let c = promote_candidate(&s.candidate("c", "overlay C"), None, None, None, &cfg).unwrap();
        assert_eq!(c.parent_version.as_deref(), Some(a.version_id.as_str()));
        assert_eq!(s.active_bytes().as_deref(), Some("overlay C"));

        rollback_overlay(&cfg.overlays_root).unwrap();
        assert_eq!(s.active_version(), Some(a.version_id.clone()));
        assert_eq!(s.active_bytes().as_deref(), Some("overlay A"));

        // A was promoted on top of the base model, so one more rollback removes the overlay.
        rollback_overlay(&cfg.overlays_root).unwrap();
        assert_eq!(s.active_version(), None);
        assert_eq!(s.active_bytes(), None);
        assert!(rollback_overlay(&cfg.overlays_root).is_err());
    }

    #[test]
    fn a_rejected_candidate_leaves_the_active_overlay_alone() {
        let s = Scratch::new("rejected");
        let cfg = s.cfg();
        let a = promote_candidate(&s.candidate("a", "overlay A"), None, None, None, &cfg).unwrap();
        let bad = s.candidate("bad", "overlay BAD");
        fs::write(bad.with_file_name("summary.json"), r#"{"best_tau": 0.0, "best_surr": 0.0}"#).unwrap();
        let r = promote_candidate(&bad, None, None, None, &cfg).unwrap();
        assert_eq!(r.verdict, "REJECTED");
        assert_eq!(s.active_version(), Some(a.version_id));
        assert_eq!(s.active_bytes().as_deref(), Some("overlay A"));
    }

    #[test]
    fn a_summary_that_cannot_be_read_is_a_failure() {
        let s = Scratch::new("bad_summary");
        let cfg = s.cfg();
        let overlay = s.candidate("x", "overlay X");

        // Malformed JSON beside the overlay.
        fs::write(overlay.with_file_name("summary.json"), "{ not json").unwrap();
        let v = evaluate_gate(&overlay, None, None, None, &cfg);
        assert!(!v.passed);
        assert_eq!(status_of(&v.checks, "Dream summary"), "failed");
        assert_eq!(status_of(&v.checks, "KL-safe step found"), "skipped");
        assert!(!v.reason.contains("passed"), "reason: {}", v.reason);

        // A summary named on the command line that does not exist.
        let missing = s.0.join("nowhere.json");
        let v = evaluate_gate(&overlay, Some(&missing), None, None, &cfg);
        assert!(!v.passed);
        assert_eq!(status_of(&v.checks, "Dream summary"), "failed");

        // No summary at all.
        fs::remove_file(overlay.with_file_name("summary.json")).unwrap();
        let v = evaluate_gate(&overlay, None, None, None, &cfg);
        assert!(!v.passed);
        assert_eq!(status_of(&v.checks, "Dream summary"), "failed");

        // `--force` still promotes, and says what it overrode.
        let forced = GateConfig { force: true, ..s.cfg() };
        let v = evaluate_gate(&overlay, None, None, None, &forced);
        assert!(v.passed);
        assert!(v.reason.starts_with("FORCED"), "reason: {}", v.reason);
    }

    #[test]
    fn checks_that_did_not_run_are_reported_as_skipped() {
        // What the nightly cycle does: a good summary and no held-out results.
        let s = Scratch::new("skipped");
        let cfg = s.cfg();
        let overlay = s.candidate("x", "overlay X");
        let v = evaluate_gate(&overlay, None, None, None, &cfg);
        assert!(v.passed);
        assert_eq!(status_of(&v.checks, "KL-safe step found"), "passed");
        assert_eq!(status_of(&v.checks, "BF16 serve-time audit"), "passed");
        assert_eq!(status_of(&v.checks, "Held-out regression"), "skipped");
        assert!(v.reason.contains("Not checked: held-out regression"), "reason: {}", v.reason);

        // A summary without the BF16 audit: that check is skipped, not passed.
        fs::write(overlay.with_file_name("summary.json"), r#"{"best_tau": 1.0, "best_surr": 0.02}"#).unwrap();
        let v = evaluate_gate(&overlay, None, None, None, &cfg);
        assert!(v.passed);
        assert_eq!(status_of(&v.checks, "BF16 serve-time audit"), "skipped");

        // The report and the stored entry carry the same list.
        let e = promote_candidate(&overlay, None, None, None, &cfg).unwrap();
        assert_eq!(e.checks, v.checks);
        let report = fs::read_to_string(cfg.reports_dir.join(format!("{}.md", e.version_id))).unwrap();
        assert!(report.contains("| Held-out regression | **skipped** |"), "report:\n{report}");
    }

    #[test]
    fn held_out_results_are_checked_when_given() {
        let s = Scratch::new("heldout");
        let cfg = s.cfg();
        let overlay = s.candidate("x", "overlay X");
        let base = s.0.join("base.jsonl");
        let cand = s.0.join("cand.jsonl");
        fs::write(&base, r#"{"samples": [{"passed": true}, {"passed": true}, {"passed": true}, {"passed": false}]}"#).unwrap();

        fs::write(&cand, r#"{"samples": [{"passed": true}, {"passed": true}, {"passed": true}, {"passed": true}]}"#).unwrap();
        let v = evaluate_gate(&overlay, None, Some(&base), Some(&cand), &cfg);
        assert!(v.passed);
        assert_eq!(status_of(&v.checks, "Held-out regression"), "passed");
        assert!(!v.reason.contains("Not checked"), "reason: {}", v.reason);

        fs::write(&cand, r#"{"samples": [{"passed": true}, {"passed": false}, {"passed": false}, {"passed": false}]}"#).unwrap();
        let v = evaluate_gate(&overlay, None, Some(&base), Some(&cand), &cfg);
        assert!(!v.passed);
        assert_eq!(status_of(&v.checks, "Held-out regression"), "failed");

        // Only one of the two files: the comparison cannot run, and that is a failure.
        let v = evaluate_gate(&overlay, None, Some(&base), None, &cfg);
        assert!(!v.passed);
    }

    #[test]
    fn promotions_in_the_same_second_keep_separate_archives() {
        let s = Scratch::new("same_second");
        let cfg = s.cfg();
        // Three promotions in a row take far less than a second each, so at least two share one.
        let entries: Vec<VersionEntry> = ["one", "two", "three"]
            .iter()
            .map(|n| promote_candidate(&s.candidate(n, &format!("overlay {n}")), None, None, None, &cfg).unwrap())
            .collect();
        let mut ids: Vec<&str> = entries.iter().map(|e| e.version_id.as_str()).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 3, "version ids must be unique: {entries:?}");
        for (e, n) in entries.iter().zip(["one", "two", "three"]) {
            assert_eq!(fs::read_to_string(&e.overlay_path).unwrap(), format!("overlay {n}"));
        }
        assert_eq!(load_state(&cfg.overlays_root).history.len(), 3);
        assert_eq!(s.active_bytes().as_deref(), Some("overlay three"));
    }

    #[test]
    fn an_existing_version_directory_is_never_reused() {
        let s = Scratch::new("version_dir");
        let root = s.0.join("overlays");
        let (id1, dir1) = create_version_dir(&root, "2026-01-01_000000").unwrap();
        fs::write(dir1.join("overlay.safetensors"), "first").unwrap();
        let (id2, dir2) = create_version_dir(&root, "2026-01-01_000000").unwrap();
        assert_eq!(id1, "2026-01-01_000000");
        assert_eq!(id2, "2026-01-01_000000-2");
        assert_ne!(dir1, dir2);
        assert_eq!(fs::read_to_string(dir1.join("overlay.safetensors")).unwrap(), "first");
    }

    #[test]
    fn concurrent_promotions_keep_every_history_entry() {
        let s = Scratch::new("concurrent");
        let cfg = s.cfg();
        let cands: Vec<PathBuf> = (0..4).map(|i| s.candidate(&format!("t{i}"), &format!("overlay {i}"))).collect();
        let handles: Vec<_> = cands
            .into_iter()
            .map(|c| {
                let cfg = cfg.clone();
                std::thread::spawn(move || promote_candidate(&c, None, None, None, &cfg).map(|e| e.version_id).map_err(|e| e.to_string()))
            })
            .collect();
        let mut ids: Vec<String> = handles.into_iter().map(|h| h.join().unwrap().unwrap()).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 4);
        let state = load_state(&cfg.overlays_root);
        assert_eq!(state.history.len(), 4);
        assert!(!cfg.overlays_root.join("store.lock").exists(), "the lock is released");
    }

    #[test]
    fn rotation_keeps_the_version_a_rollback_would_restore() {
        let s = Scratch::new("rotation");
        let cfg = GateConfig { max_keep_versions: 2, ..s.cfg() };
        let a = promote_candidate(&s.candidate("a", "overlay A"), None, None, None, &cfg).unwrap();
        let b = promote_candidate(&s.candidate("b", "overlay B"), None, None, None, &cfg).unwrap();
        // Rejected nights push A and B out of the newest two entries.
        for i in 0..3 {
            let bad = s.candidate(&format!("bad{i}"), "overlay BAD");
            fs::write(bad.with_file_name("summary.json"), r#"{"best_tau": 0.0, "best_surr": 0.0}"#).unwrap();
            promote_candidate(&bad, None, None, None, &cfg).unwrap();
        }
        assert!(PathBuf::from(&a.overlay_path).exists(), "the rollback target is kept");
        assert!(PathBuf::from(&b.overlay_path).exists(), "the active version is kept");
        rollback_overlay(&cfg.overlays_root).unwrap();
        assert_eq!(s.active_bytes().as_deref(), Some("overlay A"));
    }

    #[test]
    fn history_written_by_an_older_version_still_loads() {
        let s = Scratch::new("old_history");
        let root = s.0.join("overlays");
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("active.json"),
            r#"{"current_version": "v1", "current_overlay": "x", "updated_utc": "t", "history": [
                {"version_id": "v1", "timestamp_utc": "t", "overlay_path": "x", "parent_version": null,
                 "verdict": "PROMOTED", "gate_reason": "r", "best_tau": 0.8, "best_surr": 0.02,
                 "canary_kl": 0.003, "bf16_within_kl": true, "note": ""}]}"#,
        )
        .unwrap();
        let state = load_state(&root);
        assert_eq!(state.current_version.as_deref(), Some("v1"));
        assert!(state.history[0].checks.is_empty());
    }
}
