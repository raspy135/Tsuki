//! High-speed streaming pure-Rust waking-log distiller (`tsuki distill`).
//!
//! Reads multi-hundred-MB `waking_logs/**/<date>.jsonl` files newest-first in constant RAM
//! (reverse 4 MiB block reader — zero full-file slurp!), extracts high-signal failure/recovery
//! turns, prunes 60+ tool schemas down to compact relevant subsets, and outputs verifiable
//! JSONL tasks for `tsuki collect` and `tsuki dream`.

use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct DistillArgs {
    pub waking_log_dir: PathBuf,
    pub out_jsonl: PathBuf,
    pub users: Vec<String>,
    pub max_tasks: usize,
    pub max_chars: usize,
    pub max_tools: usize,
    pub include_loops: bool,
    pub include_aborts: bool,
    pub include_retries: bool,
    pub include_tool_errors: bool,
    pub infer_expected_tool: bool,
}

impl Default for DistillArgs {
    fn default() -> Self {
        Self {
            waking_log_dir: PathBuf::from(r"C:\Users\raspb\git\tsuki\data\waking_logs"),
            out_jsonl: PathBuf::from(r"C:\Users\raspb\git\tsuki\tasks\distilled_waking.jsonl"),
            users: Vec::new(),
            max_tasks: 24,
            max_chars: 6000,
            max_tools: 8,
            include_loops: true,
            include_aborts: true,
            include_retries: true,
            include_tool_errors: true,
            infer_expected_tool: true,
        }
    }
}

fn fnv1a_hex(data: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn take_head_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn take_tail_chars(s: &str, n: usize) -> &str {
    let total = s.chars().count();
    if total <= n {
        return s;
    }
    match s.char_indices().nth(total - n) {
        Some((idx, _)) => &s[idx..],
        None => s,
    }
}

fn msg_chars(m: &Value) -> usize {
    match m.get("content") {
        Some(Value::String(s)) => s.chars().count(),
        Some(v) => v.to_string().chars().count(),
        None => 0,
    }
}

/// Keeps system prompt (capped at 1,800 chars) + most recent turns within `max_chars` (UTF-8 safe).
fn trim_messages(messages: &[Value], max_chars: usize) -> Vec<Value> {
    let total: usize = messages.iter().map(msg_chars).sum();
    if total <= max_chars {
        return messages.to_vec();
    }

    let mut out: Vec<Value> = Vec::new();
    let mut budget = max_chars as isize;
    let mut start_idx = 0usize;

    if let Some(first) = messages.first() {
        if first.get("role").and_then(|v| v.as_str()) == Some("system") {
            let mut sys_m = first.clone();
            if let Some(s) = sys_m.get("content").and_then(|v| v.as_str()) {
                if s.chars().count() > 1800 {
                    let cut = format!("{}\n...[truncated]", take_head_chars(s, 1800));
                    if let Some(obj) = sys_m.as_object_mut() {
                        obj.insert("content".into(), Value::String(cut));
                    }
                }
            }
            budget -= msg_chars(&sys_m) as isize;
            out.push(sys_m);
            start_idx = 1;
        }
    }

    let mut tail: Vec<Value> = Vec::new();
    for m in messages[start_idx..].iter().rev() {
        let mc = msg_chars(m) as isize;
        if !tail.is_empty() && budget - mc < 0 {
            break;
        }
        let mut m_owned = m.clone();
        let cap = (budget.max(1200)) as usize;
        if (mc as usize) > cap {
            if let Some(s) = m_owned.get("content").and_then(|v| v.as_str()) {
                let cut = format!("...[truncated]\n{}", take_tail_chars(s, cap));
                if let Some(obj) = m_owned.as_object_mut() {
                    obj.insert("content".into(), Value::String(cut));
                }
            }
        }
        budget -= msg_chars(&m_owned) as isize;
        tail.push(m_owned);
        if budget <= 0 {
            break;
        }
    }
    tail.reverse();

    // Ensure trimmed conversation doesn't start with an orphaned `tool` message right after `system`.
    while let Some(first_t) = tail.first() {
        if first_t.get("role").and_then(|v| v.as_str()) == Some("tool") && tail.len() > 1 {
            tail.remove(0);
        } else {
            break;
        }
    }

    out.extend(tail);
    out
}

fn tool_name(tool: &Value) -> Option<&str> {
    let f = tool.get("function").filter(|v| v.is_object()).unwrap_or(tool);
    f.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
}

/// Prunes huge 60+ tool schemas down to `max_tools` relevant tools:
/// 1. Every tool called in `response.tool_calls`
/// 2. Every tool referenced in the trimmed messages (`assistant.tool_calls` / `tool.name`)
/// 3. Diverse distractor tools from the remaining schema list up to `max_tools`
fn prune_tools(
    all_tools: &[Value],
    trimmed_msgs: &[Value],
    resp_tool_names: &[String],
    max_tools: usize,
) -> Vec<Value> {
    if all_tools.is_empty() || max_tools == 0 || all_tools.len() <= max_tools {
        return all_tools.to_vec();
    }

    let mut must_keep: Vec<String> = Vec::new();
    let mut keep_set: HashSet<String> = HashSet::new();
    let mut add_keep = |name: &str| {
        if !name.is_empty() && keep_set.insert(name.to_string()) {
            must_keep.push(name.to_string());
        }
    };

    for n in resp_tool_names {
        add_keep(n);
    }
    for m in trimmed_msgs.iter().rev() {
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs {
                if let Some(n) = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                {
                    add_keep(n);
                }
            }
        }
        if let Some(n) = m.get("name").and_then(|v| v.as_str()) {
            add_keep(n);
        }
    }

    let mut by_name: HashMap<String, &Value> = HashMap::new();
    for t in all_tools {
        if let Some(n) = tool_name(t) {
            by_name.entry(n.to_string()).or_insert(t);
        }
    }

    let mut selected: Vec<Value> = Vec::with_capacity(max_tools);
    let mut selected_names: HashSet<String> = HashSet::new();

    for n in &must_keep {
        if selected.len() >= max_tools {
            break;
        }
        if let Some(&tv) = by_name.get(n) {
            if selected_names.insert(n.clone()) {
                selected.push(tv.clone());
            }
        }
    }

    // Fill remaining slots with evenly spaced distractors from `all_tools`
    let rem = max_tools.saturating_sub(selected.len());
    if rem > 0 {
        let stride = (all_tools.len() / rem.max(1)).max(1);
        for pass in 0..2 {
            let mut idx = 0usize;
            while idx < all_tools.len() && selected.len() < max_tools {
                let tv = &all_tools[idx];
                if let Some(n) = tool_name(tv) {
                    if selected_names.insert(n.to_string()) {
                        selected.push(tv.clone());
                    }
                }
                idx += if pass == 0 { stride } else { 1 };
            }
        }
    }

    selected
}

/// Streams lines of a potentially huge JSONL file in REVERSE order (newest first) using 4 MiB chunks.
fn for_each_line_reverse<F>(path: &Path, mut cb: F) -> std::io::Result<()>
where
    F: FnMut(&str) -> bool, // return `false` to stop early
{
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len == 0 {
        return Ok(());
    }

    const CHUNK_SIZE: u64 = 4 * 1024 * 1024;
    let mut pos = file_len;
    let mut carry: Vec<u8> = Vec::new();
    let mut buf = vec![0u8; CHUNK_SIZE as usize];

    while pos > 0 {
        let read_len = pos.min(CHUNK_SIZE) as usize;
        pos -= read_len as u64;
        file.seek(SeekFrom::Start(pos))?;
        file.read_exact(&mut buf[..read_len])?;

        // Concatenate `buf[..read_len]` + `carry` (which holds the prefix of the line split across chunk boundary)
        let mut combined = Vec::with_capacity(read_len + carry.len());
        combined.extend_from_slice(&buf[..read_len]);
        combined.extend_from_slice(&carry);
        carry.clear();

        let mut end = combined.len();
        let mut i = end;
        while i > 0 {
            i -= 1;
            if combined[i] == b'\n' {
                let line_bytes = &combined[i + 1..end];
                end = i;
                if !line_bytes.is_empty() {
                    let s = String::from_utf8_lossy(line_bytes);
                    let trimmed = s.trim();
                    if !trimmed.is_empty() && !cb(trimmed) {
                        return Ok(());
                    }
                }
            }
        }

        if pos == 0 {
            if end > 0 {
                let s = String::from_utf8_lossy(&combined[..end]);
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    let _ = cb(trimmed);
                }
            }
        } else {
            carry.extend_from_slice(&combined[..end]);
        }
    }

    Ok(())
}

fn collect_jsonl_files(root: &Path, users: &[String]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if !root.exists() {
        return files;
    }
    let dirs: Vec<PathBuf> = if users.is_empty() {
        let mut d = Vec::new();
        if let Ok(rd) = fs::read_dir(root) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    d.push(p);
                } else if p.extension().and_then(|x| x.to_str()) == Some("jsonl") {
                    files.push(p);
                }
            }
        }
        d
    } else {
        users.iter().map(|u| root.join(u)).filter(|p| p.exists()).collect()
    };

    for dir in dirs {
        if let Ok(rd) = fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_file() && p.extension().and_then(|x| x.to_str()) == Some("jsonl") {
                    files.push(p);
                }
            }
        }
    }

    // Sort newest date filename first!
    files.sort_by(|a, b| {
        let fa = a.file_name().unwrap_or_default();
        let fb = b.file_name().unwrap_or_default();
        fb.cmp(fa).then_with(|| b.cmp(a))
    });
    files
}

fn extract_response_tool_names(rec: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(tcs) = rec
        .get("response")
        .and_then(|r| r.get("tool_calls"))
        .and_then(|v| v.as_array())
    {
        for tc in tcs {
            if let Some(n) = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                out.push(n.to_string());
            }
        }
    }
    out
}

fn last_assistant_tool_names(msgs: &[Value]) -> HashSet<String> {
    let mut out = HashSet::new();
    for m in msgs.iter().rev() {
        if m.get("role").and_then(|v| v.as_str()) == Some("assistant") {
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    if let Some(n) = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                    {
                        out.insert(n.to_string());
                    }
                }
            }
            break;
        }
    }
    out
}

pub fn run_distill(args: &DistillArgs) -> Result<usize, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let files = collect_jsonl_files(&args.waking_log_dir, &args.users);
    if files.is_empty() {
        println!(
            "[tsuki-distill] No waking_logs found in {}",
            args.waking_log_dir.display()
        );
        return Ok(0);
    }

    let mut seen: HashSet<String> = HashSet::new();
    let mut dreams: Vec<Value> = Vec::new();
    let mut scanned_lines = 0usize;
    let mut trigger_counts: HashMap<&'static str, usize> = HashMap::new();
    let mut pruned_tools_before = 0usize;
    let mut pruned_tools_after = 0usize;
    let mut expected_tool_count = 0usize;

    // Prevent a single trigger type (e.g. tool_err) from starving other signals when max_tasks >= 8
    let per_bucket_cap = if args.max_tasks >= 8 {
        (args.max_tasks * 2) / 3
    } else {
        args.max_tasks
    };
    let mut primary_bucket_counts: HashMap<&'static str, usize> = HashMap::new();

    for fp in &files {
        if dreams.len() >= args.max_tasks {
            break;
        }
        let user_fallback = fp
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("default")
            .to_string();

        for_each_line_reverse(fp, |raw| {
            if dreams.len() >= args.max_tasks {
                return false;
            }
            scanned_lines += 1;

            // Fast ASCII pre-filter before full JSON parse (skips clean turns 20x faster!)
            if !raw.contains("\"tool_error_in_prompt\":true")
                && !raw.contains("\"tool_error_in_prompt\": true")
                && !raw.contains("\"has_loop_suspect\":true")
                && !raw.contains("\"has_loop_suspect\": true")
                && !raw.contains("\"hit_max_tokens\":true")
                && !raw.contains("\"hit_max_tokens\": true")
                && !raw.contains("\"client_aborted\":true")
                && !raw.contains("\"client_aborted\": true")
                && !raw.contains("\"is_retry\":true")
                && !raw.contains("\"is_retry\": true")
            {
                return true;
            }

            let Ok(rec) = serde_json::from_str::<Value>(raw) else {
                return true;
            };
            let Some(sig) = rec.get("signals").and_then(|v| v.as_object()) else {
                return true;
            };
            let Some(req) = rec.get("request").and_then(|v| v.as_object()) else {
                return true;
            };
            let Some(msgs) = req.get("messages").and_then(|v| v.as_array()) else {
                return true;
            };
            if msgs.is_empty() {
                return true;
            }

            let b = |k: &str| sig.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
            let mut triggered: Vec<&'static str> = Vec::new();
            if args.include_loops && (b("has_loop_suspect") || b("hit_max_tokens")) {
                triggered.push("loop_or_len");
            }
            if args.include_aborts && b("client_aborted") {
                triggered.push("abort");
            }
            if args.include_retries && b("is_retry") {
                triggered.push("retry");
            }
            if args.include_tool_errors && b("tool_error_in_prompt") {
                triggered.push("tool_err");
            }
            if triggered.is_empty() {
                return true;
            }

            let primary_bucket = triggered[0];
            if *primary_bucket_counts.get(primary_bucket).unwrap_or(&0) >= per_bucket_cap
                && dreams.len() + 2 < args.max_tasks
            {
                return true;
            }

            let trimmed = trim_messages(msgs, args.max_chars);
            let hash_bytes = serde_json::to_vec(&trimmed).unwrap_or_default();
            let h = fnv1a_hex(&hash_bytes);
            if !seen.insert(h.clone()) {
                return true;
            }

            let raw_tools = req
                .get("tools")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let resp_tcs = extract_response_tool_names(&rec);
            let pruned = prune_tools(&raw_tools, &trimmed, &resp_tcs, args.max_tools);
            if !raw_tools.is_empty() {
                pruned_tools_before += raw_tools.len();
                pruned_tools_after += pruned.len();
            }

            let verifier = if !pruned.is_empty() {
                "tool_schema"
            } else {
                "anti_loop"
            };

            let resp_fin = rec
                .get("response")
                .and_then(|r| r.get("finish_reason"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let clean_resp = !b("has_loop_suspect")
                && !b("hit_max_tokens")
                && !b("client_aborted")
                && resp_fin != "length";

            let mut require_tool_call = false;
            let mut expected_tool: Option<String> = None;
            if verifier == "tool_schema" && clean_resp && !resp_tcs.is_empty() {
                let pruned_names: HashSet<String> = pruned
                    .iter()
                    .filter_map(|t| tool_name(t).map(|s| s.to_string()))
                    .collect();
                if triggered.contains(&"tool_err") {
                    require_tool_call = true;
                    if args.infer_expected_tool {
                        let prev_tools = last_assistant_tool_names(&trimmed);
                        // Prefer a recovery tool that switched away from the failing tool; else first valid recovery tool
                        let cand = resp_tcs
                            .iter()
                            .find(|t| pruned_names.contains(*t) && !prev_tools.contains(*t))
                            .or_else(|| resp_tcs.iter().find(|t| pruned_names.contains(*t)));
                        if let Some(et) = cand {
                            expected_tool = Some(et.clone());
                            expected_tool_count += 1;
                        }
                    }
                }
            }

            let max_tokens = req
                .get("max_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(1024)
                .clamp(256, 1536);

            let user = rec
                .get("user")
                .and_then(|v| v.as_str())
                .unwrap_or(&user_fallback);

            let mut task_obj = Map::new();
            task_obj.insert("id".into(), json!(format!("dream_{}", &h[..10])));
            task_obj.insert("source".into(), json!("waking_log"));
            task_obj.insert("dream_triggers".into(), json!(triggered));
            task_obj.insert("user".into(), json!(user));
            task_obj.insert("verifier".into(), json!(verifier));
            task_obj.insert("require_tool_call".into(), json!(require_tool_call));
            if let Some(et) = expected_tool {
                task_obj.insert("expected_tool".into(), json!(et));
            }
            if !resp_tcs.is_empty() {
                task_obj.insert("observed_tools".into(), json!(resp_tcs));
            }
            task_obj.insert("messages".into(), Value::Array(trimmed));
            task_obj.insert("tools".into(), Value::Array(pruned));
            task_obj.insert("max_tokens".into(), json!(max_tokens));

            for &tr in &triggered {
                *trigger_counts.entry(tr).or_insert(0) += 1;
            }
            *primary_bucket_counts.entry(primary_bucket).or_insert(0) += 1;
            dreams.push(Value::Object(task_obj));
            true
        })?;
    }

    if let Some(parent) = args.out_jsonl.parent() {
        fs::create_dir_all(parent)?;
    }
    let out_f = File::create(&args.out_jsonl)?;
    let mut w = BufWriter::new(out_f);
    for d in &dreams {
        writeln!(w, "{}", serde_json::to_string(d)?)?;
    }
    w.flush()?;

    let avg_before = if pruned_tools_after > 0 {
        pruned_tools_before as f64 / dreams.iter().filter(|d| !d["tools"].as_array().map_or(true, |a| a.is_empty())).count().max(1) as f64
    } else {
        0.0
    };
    let avg_after = if pruned_tools_after > 0 {
        pruned_tools_after as f64 / dreams.iter().filter(|d| !d["tools"].as_array().map_or(true, |a| a.is_empty())).count().max(1) as f64
    } else {
        0.0
    };

    println!(
        "[tsuki-distill] Extracted {} dream tasks (scanned {} lines across {} files in {:.2}s)",
        dreams.len(),
        scanned_lines,
        files.len(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "[tsuki-distill] Triggers: {:?} | Tool pruning: {:.1} -> {:.1} tools/task | Inferred expected_tool: {}",
        trigger_counts, avg_before, avg_after, expected_tool_count
    );
    println!("[tsuki-distill] Wrote -> {}", args.out_jsonl.display());
    Ok(dreams.len())
}
