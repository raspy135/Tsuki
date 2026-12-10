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
        Self {
            task_name: "TsukiNightlyDream".into(),
            time_hhmm: "02:30".into(),
            idle_mins: 20,
            opsd: true,
            base_url: "http://127.0.0.1:8001".into(),
            model: "qwen4-35b-a3b".into(),
            model_dir: PathBuf::from(r"c:\Users\raspb\git\smalltide\models\Qwen4-35B-A3B-NVFP4"),
            print_only: false,
        }
    }
}

pub fn install_windows_schedule(args: &ScheduleInstallArgs) -> Result<(), Box<dyn std::error::Error>> {
    let exe: PathBuf = std::env::current_exe()
        .unwrap_or_else(|_| PathBuf::from(r"C:\Users\raspb\git\tsuki\target\release\tsuki.exe"));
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
    Ok(())
}

pub fn uninstall_windows_schedule(task_name: &str) -> Result<(), Box<dyn std::error::Error>> {
    let status = Command::new("schtasks")
        .args(["/Delete", "/F", "/TN", task_name])
        .status()?;
    if !status.success() {
        return Err(format!("schtasks /Delete failed with status {status}").into());
    }
    println!("[tsuki-schedule] Removed Windows Scheduled Task '{task_name}'.");
    Ok(())
}
