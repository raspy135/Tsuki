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
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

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
            overlays_root: PathBuf::from(r"C:\Users\raspb\git\tsuki\overlays"),
            reports_dir: PathBuf::from(r"C:\Users\raspb\git\tsuki\reports"),
            skills_dir: PathBuf::from(r"C:\Users\raspb\git\tsuki\skills"),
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
    if !overlay_path.exists() {
        return GateVerdict {
            passed: false,
            reason: format!("Overlay file does not exist: {}", overlay_path.display()),
            best_tau: None,
            best_surr: None,
            canary_kl: None,
            bf16_within_kl: None,
            block_lines: Vec::new(),
        };
    }

    let mut best_tau = None;
    let mut best_surr = None;
    let mut canary_kl = None;
    let mut bf16_within_kl = None;
    let mut block_lines = Vec::new();
    let mut failures: Vec<String> = Vec::new();

    // Auto-discover summary JSON beside overlay (`tsuki_rust_summary.json` or `summary.json`)
    let inferred_summary = overlay_path.parent().and_then(|p| {
        let a = p.join("tsuki_rust_summary.json");
        if a.exists() {
            Some(a)
        } else {
            let b = p.join("summary.json");
            if b.exists() { Some(b) } else { None }
        }
    });
    let sum_path = summary_json
        .map(|p| p.to_path_buf())
        .or(inferred_summary);

    if let Some(sp) = sum_path {
        if let Ok(raw) = fs::read_to_string(&sp) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                best_tau = v.get("best_tau").and_then(|x| x.as_f64());
                best_surr = v.get("best_surr").and_then(|x| x.as_f64());
                canary_kl = v.get("canary_k3_kl").and_then(|x| x.as_f64());
                bf16_within_kl = v
                    .get("audit_bf16_bake")
                    .and_then(|b| b.get("within_kl"))
                    .and_then(|x| x.as_bool());

                if best_tau.unwrap_or(0.0) <= 0.0 {
                    failures.push("best_tau == 0 (no valid KL-safe step found)".into());
                }
                if best_surr.unwrap_or(0.0) <= 0.0 {
                    failures.push(format!("best_surr <= 0 ({:?})", best_surr));
                }
                if bf16_within_kl == Some(false) {
                    failures.push("BF16-baked serve-time audit exceeded Canary KL budget".into());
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
        }
    }

    // Optional held-out regression gate (never promote a model that regresses on held-out tasks!)
    if let (Some(bp), Some(cp)) = (base_eval_jsonl, cand_eval_jsonl) {
        match (score_eval_jsonl(bp), score_eval_jsonl(cp)) {
            (Some((b_rate, b_n, b_loops)), Some((c_rate, c_n, c_loops))) => {
                let diff = c_rate - b_rate;
                if diff < -cfg.max_regression {
                    failures.push(format!(
                        "Held-out regression: cand={:.1}% ({c_n}) vs base={:.1}% ({b_n}) (diff={:+.2}% < -{:.2}%)",
                        c_rate * 100.0,
                        b_rate * 100.0,
                        diff * 100.0,
                        cfg.max_regression * 100.0
                    ));
                }
                if c_loops > b_loops {
                    failures.push(format!("Loop regression: cand loops={c_loops} > base loops={b_loops}"));
                }
            }
            _ => {
                failures.push("Could not parse held-out eval JSONL for regression gate".into());
            }
        }
    }

    let passed = cfg.force || failures.is_empty();
    let reason = if failures.is_empty() {
        "All KL, BF16-parity, and regression gates passed".to_string()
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
    let (ver_id, iso_utc) = utc_now_strings();
    let mut state = load_state(&cfg.overlays_root);
    let parent_ver = state.current_version.clone();

    let verdict = evaluate_gate(
        candidate_overlay,
        summary_json,
        base_eval_jsonl,
        cand_eval_jsonl,
        cfg,
    );

    let ver_dir = cfg.overlays_root.join(&ver_id);
    fs::create_dir_all(&ver_dir)?;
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
        let mut pruned = 0usize;
        for old in &state.history[..keep_from] {
            if active_id.as_deref() == Some(old.version_id.as_str()) {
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

/// Atomically rolls back `overlays/current/overlay.safetensors` to the previous promoted version.
pub fn rollback_overlay(overlays_root: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut state = load_state(overlays_root);
    let cur = state.current_version.clone();
    let promoted: Vec<&VersionEntry> = state
        .history
        .iter()
        .filter(|e| e.verdict == "PROMOTED" || e.verdict == "MANUAL")
        .collect();

    if promoted.is_empty() {
        return Err("No promoted overlays in history to roll back from.".into());
    }

    // Find the promoted version strictly before `current_version`
    let prev = if let Some(ref cid) = cur {
        promoted
            .iter()
            .rev()
            .skip_while(|e| e.version_id != *cid)
            .nth(1)
            .copied()
    } else {
        promoted.last().copied()
    };

    let (_, iso_utc) = utc_now_strings();
    let cur_dir = overlays_root.join("current");

    match prev {
        Some(target) => {
            let src = PathBuf::from(&target.overlay_path);
            if !src.exists() {
                return Err(format!("Previous overlay missing: {}", src.display()).into());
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
