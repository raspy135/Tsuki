//! Stops the model server that holds the GPU before a standalone dream and starts it again
//! afterwards, with the command line it was running with.
//!
//! A standalone dream loads the model in its own process. On a GPU that cannot hold the server and
//! the dream at the same time, the server has to give the GPU up for the duration of the dream.

use crate::http_client;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

/// A server process that was stopped and can be started again.
pub struct StoppedServer {
    pub base_url: String,
    pub pid: u32,
    /// Executable path.
    pub exe: PathBuf,
    /// Full command line as the OS reports it (Windows), or the arguments joined (Linux).
    pub cmdline: String,
    /// Arguments after the executable (Linux only; Windows restarts from `cmdline`).
    pub args: Vec<String>,
    /// Working directory to start it in again.
    pub cwd: PathBuf,
    /// Environment of the process (Linux only: read from `/proc`). Empty = inherit ours.
    pub env: Vec<(String, String)>,
}

/// TCP port of an `http://host:port[/...]` URL (80 when none is given).
pub fn port_of(base_url: &str) -> Option<u16> {
    let rest = base_url.trim().strip_prefix("http://").or_else(|| base_url.trim().strip_prefix("https://"))?;
    let hostport = rest.split('/').next()?;
    match hostport.rsplit_once(':') {
        Some((_, p)) => p.parse().ok(),
        None => Some(80),
    }
}

/// `true` when the URL points at this machine (only a local server can be stopped and restarted).
pub fn is_local(base_url: &str) -> bool {
    let rest = base_url.trim().trim_start_matches("http://").trim_start_matches("https://");
    let host = rest.split('/').next().unwrap_or("").rsplit_once(':').map_or(rest, |(h, _)| h);
    matches!(host, "127.0.0.1" | "localhost" | "[::1]" | "0.0.0.0")
}

/// `true` when something answers HTTP at `base_url` (any status).
pub fn server_answers(base_url: &str) -> bool {
    let b = base_url.trim().trim_end_matches('/');
    let b = b.strip_suffix("/v1").unwrap_or(b);
    http_client::http_get(&format!("{b}/v1/models"), None, 3).is_ok()
}

/// Splits a Windows command line into arguments (double quotes group, no escape handling needed here).
fn split_cmdline(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_q = false;
    for c in s.chars() {
        match c {
            '"' => in_q = !in_q,
            c if c.is_whitespace() && !in_q => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Windows does not expose another process's working directory. A server is normally started from
/// the folder that holds its `.env` preset, so pick the folder (the executable's own or one of its
/// parents) in which a relative file argument of the command line exists.
fn guess_cwd(exe: &Path, args: &[String]) -> PathBuf {
    let exe_dir = exe.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    let mut cands = vec![exe_dir.clone()];
    let mut d = exe_dir.clone();
    for _ in 0..3 {
        match d.parent() {
            Some(p) => {
                d = p.to_path_buf();
                cands.push(d.clone());
            }
            None => break,
        }
    }
    for a in args.iter().filter(|a| !a.starts_with('-')) {
        let p = Path::new(a);
        if p.is_absolute() {
            continue;
        }
        if let Some(c) = cands.iter().find(|c| c.join(p).is_file()) {
            return c.clone();
        }
    }
    // `<repo>/target/release/<exe>`: the repository root.
    if exe_dir.file_name().map_or(false, |n| n == "release")
        && exe_dir.parent().and_then(Path::file_name).map_or(false, |n| n == "target")
    {
        if let Some(root) = exe_dir.parent().and_then(Path::parent) {
            return root.to_path_buf();
        }
    }
    exe_dir
}

/// Finds the process listening on `port` of this machine.
#[cfg(windows)]
fn find_listener(port: u16) -> Option<StoppedServer> {
    let script = format!(
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; \
         $c = Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1; \
         if ($c) {{ $p = Get-CimInstance Win32_Process -Filter \"ProcessId=$($c.OwningProcess)\"; \
         if ($p) {{ @{{ pid = [int]$p.ProcessId; exe = [string]$p.ExecutablePath; cmd = [string]$p.CommandLine }} | ConvertTo-Json -Compress }} }}"
    );
    let out = Command::new("powershell").args(["-NoProfile", "-NonInteractive", "-Command", &script]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let v: serde_json::Value = serde_json::from_str(text.trim().trim_start_matches('\u{feff}')).ok()?;
    let pid = v.get("pid")?.as_u64()? as u32;
    let exe = PathBuf::from(v.get("exe")?.as_str()?);
    let cmdline = v.get("cmd")?.as_str()?.to_string();
    if exe.as_os_str().is_empty() || cmdline.is_empty() {
        return None;
    }
    let args: Vec<String> = split_cmdline(&cmdline).into_iter().skip(1).collect();
    let cwd = guess_cwd(&exe, &args);
    Some(StoppedServer { base_url: String::new(), pid, exe, cmdline, args, cwd, env: Vec::new() })
}

#[cfg(not(windows))]
fn find_listener(port: u16) -> Option<StoppedServer> {
    // `ss -ltnpH "sport = :8001"` -> `... users:(("smalltide-cli",pid=1234,fd=7))`
    let pid: u32 = Command::new("ss")
        .args(["-ltnpH", &format!("sport = :{port}")])
        .output()
        .ok()
        .and_then(|o| {
            let t = String::from_utf8_lossy(&o.stdout).into_owned();
            let i = t.find("pid=")?;
            t[i + 4..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()
        })
        .or_else(|| {
            let o = Command::new("lsof").args(["-t", &format!("-iTCP:{port}"), "-sTCP:LISTEN"]).output().ok()?;
            String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse().ok()
        })?;
    let proc_dir = PathBuf::from(format!("/proc/{pid}"));
    let exe = std::fs::read_link(proc_dir.join("exe")).ok()?;
    let cwd = std::fs::read_link(proc_dir.join("cwd")).ok()?;
    let nul_split = |b: Vec<u8>| -> Vec<String> {
        b.split(|c| *c == 0).filter(|s| !s.is_empty()).map(|s| String::from_utf8_lossy(s).into_owned()).collect()
    };
    let argv = nul_split(std::fs::read(proc_dir.join("cmdline")).ok()?);
    let env = std::fs::read(proc_dir.join("environ"))
        .map(nul_split)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|kv| kv.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect();
    Some(StoppedServer {
        base_url: String::new(),
        pid,
        exe,
        cmdline: argv.join(" "),
        args: argv.into_iter().skip(1).collect(),
        cwd,
        env,
    })
}

fn kill(pid: u32, force: bool) {
    #[cfg(windows)]
    {
        let _ = force;
        let _ = Command::new("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"]).output();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("kill").args([if force { "-KILL" } else { "-TERM" }, &pid.to_string()]).output();
    }
}

/// The process listening at `base_url` on this machine, if any (nothing is stopped).
pub fn find_server(base_url: &str) -> Option<StoppedServer> {
    find_listener(port_of(base_url)?)
}

/// Stops the server listening at `base_url` (a local URL) and returns what is needed to start it
/// again. `Ok(None)` when nothing is listening there.
pub fn stop_server(base_url: &str) -> Result<Option<StoppedServer>, String> {
    let port = port_of(base_url).ok_or_else(|| format!("cannot read a port from {base_url}"))?;
    let Some(mut srv) = find_listener(port) else {
        return Ok(None);
    };
    srv.base_url = base_url.to_string();
    if srv.pid == std::process::id() {
        return Err("the server at that address is this process".into());
    }
    eprintln!("[tsuki] Stopping the model server for the dream (pid {}): {}", srv.pid, srv.cmdline);
    eprintln!("[tsuki]   it will be started again in {} when the dream ends.", srv.cwd.display());
    kill(srv.pid, false);
    let t0 = Instant::now();
    let mut forced = false;
    loop {
        std::thread::sleep(Duration::from_millis(500));
        match find_listener(port) {
            None => break,
            Some(p) if p.pid != srv.pid => break,
            Some(_) => {}
        }
        if !forced && t0.elapsed() > Duration::from_secs(15) {
            kill(srv.pid, true);
            forced = true;
        }
        if t0.elapsed() > Duration::from_secs(40) {
            return Err(format!("the server (pid {}) did not stop", srv.pid));
        }
    }
    // Let the driver hand the VRAM back before the dream measures what is free.
    std::thread::sleep(Duration::from_secs(2));
    Ok(Some(srv))
}

/// Starts a stopped server again, detached from this process, and waits until it answers.
pub fn restart_server(srv: &StoppedServer, wait_secs: u64) -> Result<(), String> {
    eprintln!("[tsuki] Starting the model server again: {}", srv.cmdline);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // `start` opens the server in a console window of its own, so it outlives this process.
        Command::new("cmd")
            .raw_arg(format!(
                "/c start \"SmallTide (restarted by tsuki)\" /D \"{}\" {}",
                srv.cwd.display(),
                srv.cmdline
            ))
            .spawn()
            .map_err(|e| format!("could not start the server again: {e}"))?;
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::process::CommandExt;
        let log = std::env::temp_dir().join("tsuki_server_restart.log");
        let out = std::fs::File::create(&log).map_err(|e| format!("{}: {e}", log.display()))?;
        let err = out.try_clone().map_err(|e| e.to_string())?;
        let mut c = Command::new(&srv.exe);
        c.args(&srv.args).current_dir(&srv.cwd).stdin(std::process::Stdio::null()).stdout(out).stderr(err);
        if !srv.env.is_empty() {
            c.env_clear().envs(srv.env.iter().cloned());
        }
        // A process group of its own: it keeps running when this terminal or cron job ends.
        c.process_group(0);
        c.spawn().map_err(|e| format!("could not start the server again: {e}"))?;
        eprintln!("[tsuki]   server output: {}", log.display());
    }
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(wait_secs) {
        std::thread::sleep(Duration::from_secs(2));
        if server_answers(&srv.base_url) {
            eprintln!("[tsuki] The model server is answering again at {} ({:.0}s).", srv.base_url, t0.elapsed().as_secs_f64());
            return Ok(());
        }
    }
    Err(format!(
        "the server did not answer at {} within {wait_secs}s. Start it by hand: cd \"{}\" && {}",
        srv.base_url,
        srv.cwd.display(),
        srv.cmdline
    ))
}
