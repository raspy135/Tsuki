//! Idle Guard & Overnight Scheduler (`scheduler.rs`):
//!
//! - `waking_idle_minutes`: inspects newest `LastWriteTime` across `data/waking_logs/**.jsonl`
//!   so overnight dreaming NEVER interferes with an active daytime coding/chat session.
//! - `tsuki schedule install` / `uninstall`: creates or removes a clean Windows Scheduled Task
//!   (`TsukiNightlyDream`) running `tsuki sleep --opsd --idle-mins 20 --auto-promote`.
//! - `tsuki schedule daemon`: lightweight zero-dependency idle watcher that triggers a nightly
//!   dream cycle automatically when the proxy has been quiet for `>= idle_mins` and at least
//!   `cooldown_hours` have elapsed since the previous dream.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

/// Returns minutes elapsed since the most recent write to any `*.jsonl` under `waking_log_dir`.
pub fn waking_idle_minutes(waking_log_dir: &Path) -> Option<f64> {
    if !waking_log_dir.exists() {
        return None;
    }
    let mut latest: Option<SystemTime> = None;
    let mut visit = |dir: &Path| {
        if let Ok(rd) = fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("jsonl") {
                    if let Ok(md) = p.metadata() {
                        if let Ok(mt) = md.modified() {
                            if latest.map_or(true, |cur| mt > cur) {
                                latest = Some(mt);
                            }
                        }
                    }
                }
            }
        }
    };
    visit(waking_log_dir);
    if let Ok(rd) = fs::read_dir(waking_log_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                visit(&p);
            }
        }
    }
    let mt = latest?;
    let elapsed = SystemTime::now().duration_since(mt).unwrap_or(Duration::ZERO);
    Some(elapsed.as_secs_f64() / 60.0)
}

/// Checks if the waking proxy has been idle for at least `min_idle_mins`.
/// Returns `Ok(true)` if safe to dream, `Ok(false)` if user is currently active.
pub fn is_idle_enough(waking_log_dir: &Path, min_idle_mins: f64) -> bool {
    if min_idle_mins <= 0.0 {
        return true;
    }
    match waking_idle_minutes(waking_log_dir) {
        Some(mins) => mins >= min_idle_mins,
        None => true,
    }
}

#[derive(Debug, Clone)]
pub struct ScheduleInstallArgs {
    pub task_name: String,
    pub time_hhmm: String,
    pub idle_mins: u64,
    pub opsd: bool,
    pub base_url: String,
    pub model: String,
    pub model_dir: PathBuf,
    pub print_only: bool,
}

impl Default for ScheduleInstallArgs {
    fn default() -> Self {
        let default_model = {
            let rel = PathBuf::from("../smalltide/models/Qwen4-35B-A3B-NVFP4");
            if rel.exists() {
                rel
            } else if let Ok(home) = std::env::var("HOME") {
                let h = PathBuf::from(home).join("models/Qwen4-35B-A3B-NVFP4");
                if h.exists() { h } else { rel }
            } else {
                rel
            }
        };
        Self {
            task_name: "TsukiNightlyDream".into(),
            time_hhmm: "02:30".into(),
            idle_mins: 20,
            opsd: true,
            base_url: "http://127.0.0.1:8001".into(),
            model: "qwen4-35b-a3b".into(),
            model_dir: default_model,
            print_only: false,
        }
    }
}

pub fn install_windows_schedule(args: &ScheduleInstallArgs) -> Result<(), Box<dyn std::error::Error>> {
    let exe: PathBuf = std::env::current_exe().unwrap_or_else(|_| {
        PathBuf::from(if cfg!(windows) {
            "target/release/tsuki.exe"
        } else {
            "target/release/tsuki"
        })
    });
    let mode_flag = if args.opsd { "--opsd" } else { "" };
    let tr = format!(
        "\"{}\" sleep {} --base-url {} --model {} --model-dir \"{}\" --idle-mins {} --auto-promote --consolidate-skills",
        exe.display(),
        mode_flag,
        args.base_url,
        args.model,
        args.model_dir.display(),
        args.idle_mins
    );
    println!("[tsuki-schedule] Scheduled Task Name : {}", args.task_name);
    println!("[tsuki-schedule] Daily Start Time    : {}", args.time_hhmm);
    println!("[tsuki-schedule] Command             : {tr}");

    #[cfg(windows)]
    {
        if args.print_only {
            println!(
                "\nRun this command in PowerShell to register:\n  schtasks /Create /F /SC DAILY /TN \"{}\" /ST {} /TR '{}'",
                args.task_name, args.time_hhmm, tr
            );
            return Ok(());
        }

        let status = Command::new("schtasks")
            .args([
                "/Create",
                "/F",
                "/SC",
                "DAILY",
                "/TN",
                &args.task_name,
                "/ST",
                &args.time_hhmm,
                "/TR",
                &tr,
            ])
            .status()?;
        if !status.success() {
            return Err(format!("schtasks /Create failed with status {status}").into());
        }
        println!("[tsuki-schedule] Installed Windows Scheduled Task '{}'.", args.task_name);
        return Ok(());
    }

    #[cfg(unix)]
    {
        let mut parts = args.time_hhmm.split(':');
        let hh: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(2);
        let mm: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(30);
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let tag = format!("# TSUKI_NIGHTLY_DREAM:{}", args.task_name);
        let cron_line = format!(
            "{mm} {hh} * * * cd \"{}\" && {tr} >> \"{}\"/reports/cron_dream.log 2>&1 {tag}",
            cwd.display(),
            cwd.display()
        );
        if args.print_only {
            println!("\nAdd this line to your crontab (`crontab -e`):\n  {cron_line}");
            return Ok(());
        }
        let existing = Command::new("crontab")
            .arg("-l")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
        let mut lines: Vec<String> = existing
            .lines()
            .filter(|l| !l.contains(&tag))
            .map(|l| l.to_string())
            .collect();
        lines.push(cron_line);
        let new_cron = format!("{}\n", lines.join("\n"));
        let mut child = Command::new("crontab")
            .arg("-")
            .stdin(std::process::Stdio::piped())
            .spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            stdin.write_all(new_cron.as_bytes())?;
        }
        let status = child.wait()?;
        if !status.success() {
            return Err(format!("crontab install failed with status {status}").into());
        }
        println!("[tsuki-schedule] Installed Linux/Unix cron job '{}'.", args.task_name);
        Ok(())
    }
}

pub fn uninstall_windows_schedule(task_name: &str) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(windows)]
    {
        let status = Command::new("schtasks")
            .args(["/Delete", "/F", "/TN", task_name])
            .status()?;
        if !status.success() {
            return Err(format!("schtasks /Delete failed with status {status}").into());
        }
        println!("[tsuki-schedule] Removed Windows Scheduled Task '{task_name}'.");
        return Ok(());
    }

    #[cfg(unix)]
    {
        let tag = format!("# TSUKI_NIGHTLY_DREAM:{task_name}");
        let existing = Command::new("crontab")
            .arg("-l")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
        let filtered: Vec<&str> = existing.lines().filter(|l| !l.contains(&tag)).collect();
        let new_cron = if filtered.is_empty() {
            String::new()
        } else {
            format!("{}\n", filtered.join("\n"))
        };
        let mut child = Command::new("crontab")
            .arg("-")
            .stdin(std::process::Stdio::piped())
            .spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            stdin.write_all(new_cron.as_bytes())?;
        }
        let status = child.wait()?;
        if !status.success() {
            return Err(format!("crontab uninstall failed with status {status}").into());
        }
        println!("[tsuki-schedule] Removed Linux/Unix cron job '{task_name}'.");
        Ok(())
    }
}

/// The overlay path as the server must be given it: absolute, whatever folder `tsuki` runs in.
pub fn absolute_overlay_path(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

/// Calls SmallTide's `POST /v1/overlay/reload` endpoint to hot-swap the active BF16/FP8 overlay
/// directly on GPU (~4–5s, zero downtime, zero MoE expert cache eviction, flushes stale KV cache).
/// Returns `Ok(true)` if the live server confirmed the reload, `Ok(false)` if skipped/unavailable.
pub fn hot_reload_server_overlay(
    base_url: &str,
    active_overlay: Option<&Path>,
) -> Result<bool, Box<dyn std::error::Error>> {
    let url = format!("{}/v1/overlay/reload", base_url.trim_end_matches('/'));
    // The server resolves the path in its own working directory, which is rarely this one, and a
    // path it cannot find means "no overlay" to it. So the path is always sent absolute.
    let active_overlay: Option<PathBuf> = active_overlay.map(absolute_overlay_path);
    let active_overlay = active_overlay.as_deref();
    let body = match active_overlay {
        Some(p) => serde_json::json!({ "overlay_path": p.display().to_string() }),
        None => serde_json::json!({ "overlay_path": serde_json::Value::Null }),
    };
    let payload = serde_json::to_vec(&body)?;
    println!(
        "[tsuki-reload] Hot-reloading overlay via {} ({})...",
        url,
        active_overlay
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "base weights".to_string())
    );
    match crate::http_client::http_post_json(&url, &payload, None, 120) {
        Ok(resp) if resp.status >= 200 && resp.status < 300 => {
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&resp.body) {
                if v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false) {
                    let applied = v.get("applied").and_then(|x| x.as_u64()).unwrap_or(0);
                    let total = v.get("total_keys").and_then(|x| x.as_u64()).unwrap_or(0);
                    let ms = v.get("elapsed_ms").and_then(|x| x.as_f64()).unwrap_or(0.0);
                    if active_overlay.is_some() && applied == 0 {
                        // The server answers "ok" when it finds no overlay file and loads the base
                        // weights instead (a server on another machine, or one that cannot read the
                        // path). That is not a successful reload of the new overlay.
                        eprintln!(
                            "[tsuki-reload] WARNING: the server at {base_url} applied no overlay weights, so it is now running the BASE model. It could not load {}. Restart the server with SMALLTIDE_OVERLAY set to that file.",
                            active_overlay.map(|p| p.display().to_string()).unwrap_or_default()
                        );
                        return Ok(false);
                    }
                    println!(
                        "[tsuki-reload] Live SmallTide hot-reloaded {applied}/{total} LoRA deltas in {ms:.0} ms (0 downtime)!"
                    );
                    return Ok(true);
                }
                let err = v.get("error").and_then(|x| x.as_str()).unwrap_or("unknown");
                eprintln!("[tsuki-reload] Server returned error: {err}");
                return Ok(false);
            }
            println!("[tsuki-reload] Server accepted overlay reload (HTTP {}).", resp.status);
            Ok(true)
        }
        Ok(resp) if resp.status == 404 => {
            eprintln!(
                "[tsuki-reload] Server at {base_url} does not expose /v1/overlay/reload yet (rebuild smalltide-cli for zero-downtime hot-reload, or restart manually)."
            );
            Ok(false)
        }
        Ok(resp) => {
            eprintln!(
                "[tsuki-reload] Reload returned HTTP {}: {}",
                resp.status,
                String::from_utf8_lossy(&resp.body)
            );
            Ok(false)
        }
        Err(e) => {
            eprintln!("[tsuki-reload] Could not reach {url} ({e}); overlay is saved on disk for next startup.");
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_overlay_path_sent_to_the_server_is_absolute() {
        let p = absolute_overlay_path(Path::new("overlays/current/overlay.safetensors"));
        assert!(p.is_absolute(), "{}", p.display());
        assert!(p.ends_with("overlays/current/overlay.safetensors"));
        // An absolute path is left as it is.
        assert_eq!(absolute_overlay_path(&p), p);
    }
}
