//! High-speed streaming pure-Rust waking-log distiller (`tsuki distill`).
//!
//! Reads multi-hundred-MB `waking_logs/**/<date>.jsonl` files newest-first in constant RAM
//! (reverse 4 MiB block reader — zero full-file slurp!). Because we scan newest-first,
//! turn `k+1`'s `role: "tool"` execution outputs are indexed BEFORE visiting turn `k`,
//! giving exact ground-truth next-turn tool execution outcomes (`OK` vs `ERROR`) in one pass!
//!
//! Extracts balanced, tool-diverse episodes across:
//!   - `tool_recovery`    : saw a tool error -> issued fixed tool call(s) -> verified OK next turn
//!   - `tool_failure`     : issued tool call(s) -> verified ERROR next turn (or unresolved tool error)
//!   - `tool_success`     : clean tool call(s) -> verified OK next turn ("what worked well")
//!   - `loop_retry_abort` : loops, max-token truncation, retries, or client aborts
//!
//! Optionally runs local-model self-distillation (`--self-distill`) to synthesize:
//!   - `skills/distilled_skills.jsonl` & `skills/DISTILLED_SKILLS.md`
//!   - per-episode `hindsight_note` + `distilled_skill` inside `tasks/distilled_waking.jsonl`

use crate::self_distill::{run_self_distill, SelfDistillConfig};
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
    pub include_successes: bool,
    pub infer_expected_tool: bool,
    pub self_distill: bool,
    pub self_distill_cfg: SelfDistillConfig,
}

impl Default for DistillArgs {
    fn default() -> Self {
        Self {
            waking_log_dir: PathBuf::from(r"C:\Users\raspb\git\tsuki\data\waking_logs"),
            out_jsonl: PathBuf::from(r"C:\Users\raspb\git\tsuki\tasks\distilled_waking.jsonl"),
            users: Vec::new(),
            max_tasks: 24,
            max_chars: 4000,
            max_tools: 6,
            include_loops: true,
            include_aborts: true,
            include_retries: true,
            include_tool_errors: true,
            include_successes: true,
            infer_expected_tool: true,
            self_distill: false,
            self_distill_cfg: SelfDistillConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
struct ToolOutcome {
    tool_name: String,
    is_error: bool,
    snippet: String,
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

/// Fast zero-dependency redactor for common API tokens, secrets, and PII (emails, user home paths)
/// before saving or sending episodes to the local model for self-distillation.
pub fn redact_secrets(input: &str) -> String {
    const PREFIXES: &[&str] = &[
        "sk-",
        "sk_",
        "ghp_",
        "gho_",
        "ghu_",
        "github_pat_",
        "AIza",
        "xoxb-",
        "xoxp-",
        "AKIA",
        "hf_",
        "eyJhbGci",
    ];
    let mut out = input.to_string();
    for pref in PREFIXES {
        let mut search_from = 0usize;
        while let Some(rel) = out[search_from..].find(pref) {
            let start = search_from + rel;
            let rest = &out[start + pref.len()..];
            let tok_len = rest
                .bytes()
                .take_while(|&b| {
                    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.'
                })
                .count();
            if tok_len >= 12 {
                let end = start + pref.len() + tok_len;
                let replacement = format!("{pref}[REDACTED]");
                out.replace_range(start..end, &replacement);
                search_from = start + replacement.len();
            } else {
                search_from = start + pref.len();
            }
        }
    }
    // Redact `Bearer <long_token>`
    let mut search_from = 0usize;
    while let Some(rel) = out[search_from..].find("Bearer ") {
        let start = search_from + rel + "Bearer ".len();
        let rest = &out[start..];
        let tok_len = rest
            .bytes()
            .take_while(|&b| {
                b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.' || b == b'='
            })
            .count();
        if tok_len >= 16 && !rest.starts_with("[REDACTED]") {
            out.replace_range(start..start + tok_len, "[REDACTED]");
            search_from = start + "[REDACTED]".len();
        } else {
            search_from = start;
        }
    }
    // Redact Windows/Unix user home directory names: `C:\Users\<name>` / `/Users/<name>` / `/home/<name>`
    for marker in ["C:\\Users\\", "c:\\Users\\", "C:/Users/", "c:/Users/", "/Users/", "/home/"] {
        let mut search_from = 0usize;
        while let Some(rel) = out[search_from..].find(marker) {
            let start = search_from + rel;
            let name_start = start + marker.len();
            let rest = &out[name_start..];
            if rest.starts_with("<USER>") {
                search_from = name_start + "<USER>".len();
                continue;
            }
            let uname_len = rest
                .bytes()
                .take_while(|&b| {
                    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.'
                })
                .count();
            if uname_len >= 2 {
                out.replace_range(name_start..name_start + uname_len, "<USER>");
                search_from = name_start + "<USER>".len();
            } else {
                search_from = name_start;
            }
        }
    }
    // Redact email addresses (`local@domain.tld` -> `<EMAIL>`)
    let mut i = 0usize;
    while i < out.len() {
        let Some(rel_at) = out[i..].find('@') else { break };
        let at = i + rel_at;
        let left_bytes = out[..at].as_bytes();
        let mut l = at;
        while l > 0 {
            let b = left_bytes[l - 1];
            if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+') {
                l -= 1;
            } else {
                break;
            }
        }
        let right_bytes = out[at + 1..].as_bytes();
        let mut r_len = 0usize;
        let mut has_dot = false;
        while r_len < right_bytes.len() {
            let b = right_bytes[r_len];
            if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-') {
                if b == b'.' {
                    has_dot = true;
                }
                r_len += 1;
            } else {
                break;
            }
        }
        let local_len = at - l;
        if local_len >= 1 && r_len >= 4 && has_dot && !out[l..at + 1 + r_len].contains("<EMAIL>") {
            let end = at + 1 + r_len;
            out.replace_range(l..end, "<EMAIL>");
            i = l + "<EMAIL>".len();
        } else {
            i = at + 1;
        }
    }
    out
}

/// Returns true if any message contains `#nolearn` opt-out marker.
fn has_nolearn_marker(msgs: &[Value]) -> bool {
    for m in msgs {
        if let Some(s) = m.get("content").and_then(|v| v.as_str()) {
            if s.contains("#nolearn") || s.contains("#NOLEARN") {
                return true;
            }
        }
    }
    false
}

fn extract_message_text(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut buf = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    if !buf.is_empty() {
                        buf.push('\n');
                    }
                    buf.push_str(t);
                }
            }
            buf
        }
        _ => String::new(),
    }
}

/// Detects when a user explicitly corrected the assistant's immediately preceding turn!
/// Handles both plain-string and multimodal-array OpenAI `user` messages, and looks back
/// up to 6 messages so 1-2 tool calls made while applying the user's fix are also captured.
fn detect_user_correction(msgs: &[Value]) -> Option<(String, String)> {
    let mut last_user_idx = None;
    for (idx, m) in msgs.iter().enumerate().rev().take(6) {
        if m.get("role").and_then(|v| v.as_str()) == Some("user") {
            last_user_idx = Some(idx);
            break;
        }
    }
    let u_idx = last_user_idx?;
    if u_idx == 0 {
        return None;
    }
    // Find the immediately preceding assistant turn before this user message
    let mut prev_asst_idx = None;
    for idx in (0..u_idx).rev() {
        if msgs[idx].get("role").and_then(|v| v.as_str()) == Some("assistant") {
            prev_asst_idx = Some(idx);
            break;
        }
    }
    let a_idx = prev_asst_idx?;

    let u_full = extract_message_text(&msgs[u_idx]);
    let u_trimmed = u_full.trim();
    if u_trimmed.is_empty() {
        return None;
    }
    // Check tail of user message (where actual user utterance sits even if framework prepends metadata)
    let u_tail = take_tail_chars(u_trimmed, 1500);
    let u_low = u_tail.to_ascii_lowercase();

    // Multilingual correction cues (Japanese + English)
    const JA_CUES: &[&str] = &[
        "違う", "ちがう", "じゃなくて", "ではなく", "間違い", "まちがい",
        "直して", "修正して", "やり直", "そうじゃない", "そうではなく",
        "ダメ", "だめ", "ミス", "バグ", "動かない", "おかしい", "間違って",
        "じゃないよ", "じゃないです", "失敗して", "変えて", "ちゃう",
    ];
    const EN_CUES: &[&str] = &[
        "that's wrong", "thats wrong", "you're wrong", "not what i",
        "instead of", "no, ", "wrong ", "incorrect", "mistake",
        "didn't work", "did not work", "doesn't work", "broken",
        "please fix", "fix that", "fix it", "don't do", "stop using",
        "actually, ", "you missed", "you forgot",
    ];
    let matched = JA_CUES.iter().any(|c| u_tail.contains(c))
        || EN_CUES.iter().any(|c| u_low.contains(c));
    if !matched {
        return None;
    }

    // Build compact snapshot of the prior assistant mistake (tool calls + text)
    let am = &msgs[a_idx];
    let mut prior = String::new();
    if let Some(tcs) = am.get("tool_calls").and_then(|v| v.as_array()) {
        for tc in tcs.iter().take(2) {
            let f = tc.get("function").unwrap_or(tc);
            let n = f.get("name").and_then(|v| v.as_str()).unwrap_or("?");
            let a = f.get("arguments").and_then(|v| v.as_str()).unwrap_or("");
            prior.push_str(&format!("tool_call: {n}({}) ", take_head_chars(a, 240)));
        }
    }
    let a_txt = extract_message_text(am);
    if !a_txt.trim().is_empty() {
        prior.push_str(take_head_chars(a_txt.trim(), 350));
    }
    if prior.trim().is_empty() {
        return None;
    }
    Some((
        redact_secrets(prior.trim()),
        redact_secrets(take_tail_chars(u_trimmed, 500)),
    ))
}

fn redact_value_strings(v: &mut Value) {
    match v {
        Value::String(s) => {
            if s.len() >= 16 {
                let r = redact_secrets(s);
                if r != *s {
                    *s = r;
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                redact_value_strings(item);
            }
        }
        Value::Object(map) => {
            for (_, val) in map.iter_mut() {
                redact_value_strings(val);
            }
        }
        _ => {}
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
        let mut out = messages.to_vec();
        for m in &mut out {
            redact_value_strings(m);
        }
        return out;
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
            redact_value_strings(&mut sys_m);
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
        redact_value_strings(&mut m_owned);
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

/// Prunes huge 60+ tool schemas down to `max_tools` relevant tools.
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
    F: FnMut(&str) -> bool,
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

    files.sort_by(|a, b| {
        let fa = a.file_name().unwrap_or_default();
        let fb = b.file_name().unwrap_or_default();
        fb.cmp(fa).then_with(|| b.cmp(a))
    });
    files
}

fn extract_response_tool_calls(rec: &Value) -> Vec<(Option<String>, String)> {
    let mut out = Vec::new();
    if let Some(tcs) = rec
        .get("response")
        .and_then(|r| r.get("tool_calls"))
        .and_then(|v| v.as_array())
    {
        for tc in tcs {
            let id = tc.get("id").and_then(|v| v.as_str()).map(|s| s.to_string());
            if let Some(n) = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                out.push((id, n.to_string()));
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

fn classify_tool_output_error(content: &str) -> bool {
    let head = take_head_chars(content, 800).to_ascii_lowercase();
    if head.contains("exit code: 0")
        || head.contains("exit code 0")
        || head.contains("\"error\": null")
        || head.contains("\"error\":null")
        || head.contains("\"error\": false")
        || head.contains("\"error\":false")
        || head.contains("\"ok\": true")
        || head.contains("\"ok\":true")
    {
        return false;
    }
    const ERR_MARKERS: &[&str] = &[
        "error",
        "failed",
        "exception",
        "traceback",
        "permission denied",
        "not found",
        "exit code",
        "invalid",
        "denied",
        "enoent",
        "syntaxerror",
        "keyerror",
        "typeerror",
        "valueerror",
        "timed out",
        "timeout",
    ];
    ERR_MARKERS.iter().any(|m| head.contains(m))
}

fn last_tool_error_snippet(msgs: &[Value]) -> Option<String> {
    for m in msgs.iter().rev().take(6) {
        if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
            let text = match m.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(v) => v.to_string(),
                None => String::new(),
            };
            if classify_tool_output_error(&text) {
                return Some(redact_secrets(take_head_chars(text.trim(), 500)));
            }
        }
    }
    None
}

/// Builds a compact, secret-redacted `observed_response` snapshot for self-distillation & OPSD.
fn extract_observed_response(rec: &Value) -> Value {
    let Some(resp) = rec.get("response").and_then(|v| v.as_object()) else {
        return Value::Null;
    };
    let content = resp
        .get("content")
        .and_then(|v| v.as_str())
        .map(|s| redact_secrets(take_head_chars(s, 3000)))
        .unwrap_or_default();
    let reasoning = resp
        .get("reasoning_content")
        .and_then(|v| v.as_str())
        .map(|s| redact_secrets(take_head_chars(s, 2000)))
        .unwrap_or_default();
    let mut tcs = resp
        .get("tool_calls")
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));
    redact_value_strings(&mut tcs);
    let finish_reason = resp
        .get("finish_reason")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    json!({
        "content": content,
        "reasoning_content": reasoning,
        "tool_calls": tcs,
        "finish_reason": finish_reason,
    })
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
    let mut kind_counts: HashMap<&'static str, usize> = HashMap::new();
    let mut tool_usage_in_dreams: HashMap<String, usize> = HashMap::new();
    let mut pruned_tools_before = 0usize;
    let mut pruned_tools_after = 0usize;
    let mut expected_tool_count = 0usize;

    // Reverse-scan ground-truth outcome map: `tool_call_id -> ToolOutcome`
    // Because we scan newest-first, turn k+1's tool output is already indexed before turn k!
    const MAX_OUTCOME_INDEX: usize = 16384;
    let mut tool_outcomes: HashMap<String, ToolOutcome> = HashMap::new();

    // Balanced bucket caps across user corrections, recoveries, failures, clean successes, and loops
    let target = args.max_tasks.max(1);
    let cap_user_corr = ((target as f64) * 0.35).ceil() as usize;
    let cap_recovery = ((target as f64) * 0.35).ceil() as usize;
    let cap_failure = ((target as f64) * 0.30).ceil() as usize;
    let cap_success = if args.include_successes {
        ((target as f64) * 0.35).ceil() as usize
    } else {
        0
    };
    let cap_loop_abort = ((target as f64) * 0.20).ceil() as usize;
    let per_tool_cap = (target / 4).max(2);

    // Oversample slightly when `--self-distill` may drop trivial turns
    let extract_limit = if args.self_distill {
        (target * 5) / 4
    } else {
        target
    };
    // Avoid scanning 500MB of ancient logs once we've scanned plenty & have enough diversity
    let max_scan_lines = 4000usize.max(extract_limit * 80);

    for fp in &files {
        if dreams.len() >= extract_limit || scanned_lines >= max_scan_lines {
            break;
        }
        let user_fallback = fp
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("default")
            .to_string();

        for_each_line_reverse(fp, |raw| {
            if dreams.len() >= extract_limit || scanned_lines >= max_scan_lines {
                return false;
            }
            scanned_lines += 1;

            let Ok(rec) = serde_json::from_str::<Value>(raw) else {
                return true;
            };
            let Some(req) = rec.get("request").and_then(|v| v.as_object()) else {
                return true;
            };
            let Some(msgs) = req.get("messages").and_then(|v| v.as_array()) else {
                return true;
            };
            if msgs.is_empty() || has_nolearn_marker(msgs) {
                return true;
            }

            // Step 1: Index any `role == "tool"` outcomes present in this (newer) request's history
            // so earlier turns (visited next) know whether their tool_call actually succeeded or errored!
            if tool_outcomes.len() > MAX_OUTCOME_INDEX {
                tool_outcomes.clear();
            }
            for m in msgs.iter().rev().take(12) {
                if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
                    if let Some(tid) = m.get("tool_call_id").and_then(|v| v.as_str()) {
                        if !tid.is_empty() && !tool_outcomes.contains_key(tid) {
                            let tname = m
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let raw_text = match m.get("content") {
                                Some(Value::String(s)) => s.clone(),
                                Some(v) => v.to_string(),
                                None => String::new(),
                            };
                            let is_error = classify_tool_output_error(&raw_text);
                            let snippet = redact_secrets(take_head_chars(raw_text.trim(), 550));
                            tool_outcomes.insert(
                                tid.to_string(),
                                ToolOutcome {
                                    tool_name: tname,
                                    is_error,
                                    snippet,
                                },
                            );
                        }
                    }
                }
            }

            let Some(sig) = rec.get("signals").and_then(|v| v.as_object()) else {
                return true;
            };
            let b = |k: &str| sig.get(k).and_then(|v| v.as_bool()).unwrap_or(false);

            let resp_fin = rec
                .get("response")
                .and_then(|r| r.get("finish_reason"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let clean_resp = !b("has_loop_suspect")
                && !b("hit_max_tokens")
                && !b("client_aborted")
                && resp_fin != "length";

            let resp_tc_pairs = extract_response_tool_calls(&rec);
            let resp_tcs: Vec<String> = resp_tc_pairs.iter().map(|(_, n)| n.clone()).collect();

            // Look up exact next-turn execution outcomes for this turn's emitted tool calls!
            let mut linked_outcomes: Vec<(String, ToolOutcome)> = Vec::new();
            for (tid_opt, tname) in &resp_tc_pairs {
                if let Some(tid) = tid_opt {
                    if let Some(mut out) = tool_outcomes.get(tid).cloned() {
                        if out.tool_name.is_empty() {
                            out.tool_name = tname.clone();
                        }
                        linked_outcomes.push((tid.clone(), out));
                    }
                }
            }
            let has_linked = !linked_outcomes.is_empty();
            let any_linked_err = linked_outcomes.iter().any(|(_, o)| o.is_error);
            let all_linked_ok = has_linked && !any_linked_err;

            // Detect explicit user correction followed by clean recovery/fix!
            let user_corr_opt = if clean_resp {
                detect_user_correction(msgs)
            } else {
                None
            };
            let resp_has_body = !resp_tcs.is_empty()
                || rec
                    .get("response")
                    .and_then(|r| r.get("content"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().chars().count() >= 24)
                    .unwrap_or(false);

            // Classify episode kind (user corrections, recoveries, verified failures, verified successes, loops)
            let mut triggered: Vec<&'static str> = Vec::new();
            let episode_kind: &'static str;

            if user_corr_opt.is_some() && clean_resp && !any_linked_err && (all_linked_ok || (resp_tcs.is_empty() && resp_has_body)) {
                // Highest-value signal: model made a mistake -> user pointed it out -> model fixed it cleanly!
                triggered.push("user_correction");
                if all_linked_ok {
                    triggered.push("verified_recovery");
                }
                episode_kind = "user_correction";
            } else if args.include_loops && (b("has_loop_suspect") || b("hit_max_tokens")) {
                triggered.push("loop_or_len");
                episode_kind = "loop_retry_abort";
            } else if args.include_aborts && b("client_aborted") {
                triggered.push("abort");
                episode_kind = "loop_retry_abort";
            } else if args.include_retries && b("is_retry") {
                triggered.push("retry");
                episode_kind = "loop_retry_abort";
            } else if args.include_tool_errors && any_linked_err {
                // Exact failing tool call turn whose next-turn result came back ERROR!
                triggered.push("tool_call_failed");
                if b("tool_error_in_prompt") {
                    triggered.push("tool_err");
                }
                episode_kind = "tool_failure";
            } else if args.include_tool_errors && b("tool_error_in_prompt") && clean_resp && all_linked_ok {
                // Gold-tier: saw a tool error -> emitted a fix -> verified OK next turn!
                triggered.push("tool_err");
                triggered.push("verified_recovery");
                episode_kind = "tool_recovery";
            } else if args.include_tool_errors && b("tool_error_in_prompt") {
                triggered.push("tool_err");
                episode_kind = "tool_failure";
            } else if args.include_successes && clean_resp && all_linked_ok && !resp_tcs.is_empty() {
                // Verified clean success ("うまくいったもの")
                triggered.push("verified_tool_success");
                episode_kind = "tool_success";
            } else {
                return true;
            }

            // Enforce balanced bucket quotas
            let cur_bucket = *kind_counts.get(episode_kind).unwrap_or(&0);
            let bucket_cap = match episode_kind {
                "user_correction" => cap_user_corr,
                "tool_recovery" => cap_recovery,
                "tool_failure" => cap_failure,
                "tool_success" => cap_success,
                _ => cap_loop_abort,
            };
            if cur_bucket >= bucket_cap {
                return true;
            }

            // Enforce per-tool diversity (never throttle user_correction or tool_recovery!)
            if let Some(primary_tool) = resp_tcs.first() {
                let tc_cnt = *tool_usage_in_dreams.get(primary_tool).unwrap_or(&0);
                if episode_kind != "tool_recovery" && episode_kind != "user_correction" && tc_cnt >= per_tool_cap {
                    return true;
                }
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

            let mut require_tool_call = false;
            let mut expected_tool: Option<String> = None;
            if verifier == "tool_schema" && clean_resp && !resp_tcs.is_empty() {
                let pruned_names: HashSet<String> = pruned
                    .iter()
                    .filter_map(|t| tool_name(t).map(|s| s.to_string()))
                    .collect();
                if episode_kind == "tool_recovery" || episode_kind == "tool_success" {
                    require_tool_call = true;
                    if args.infer_expected_tool {
                        let prev_tools = last_assistant_tool_names(&trimmed);
                        let cand = if episode_kind == "tool_recovery" {
                            resp_tcs
                                .iter()
                                .find(|t| pruned_names.contains(*t) && !prev_tools.contains(*t))
                                .or_else(|| resp_tcs.iter().find(|t| pruned_names.contains(*t)))
                        } else {
                            resp_tcs.iter().find(|t| pruned_names.contains(*t))
                        };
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

            let outcomes_json: Vec<Value> = linked_outcomes
                .iter()
                .map(|(tid, o)| {
                    json!({
                        "tool_call_id": tid,
                        "tool_name": o.tool_name,
                        "is_error": o.is_error,
                        "snippet": o.snippet,
                    })
                })
                .collect();

            let mut task_obj = Map::new();
            task_obj.insert("id".into(), json!(format!("dream_{}", &h[..10])));
            task_obj.insert("source".into(), json!("waking_log"));
            task_obj.insert("episode_kind".into(), json!(episode_kind));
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
            task_obj.insert("observed_response".into(), extract_observed_response(&rec));
            if !outcomes_json.is_empty() {
                task_obj.insert("observed_tool_outcomes".into(), Value::Array(outcomes_json));
            }
            if b("tool_error_in_prompt") {
                if let Some(pe) = last_tool_error_snippet(&trimmed) {
                    task_obj.insert("prior_error_snippet".into(), json!(pe));
                }
            }
            if let Some((prior_mistake, user_corr)) = user_corr_opt {
                task_obj.insert("prior_assistant_mistake".into(), json!(prior_mistake));
                task_obj.insert("user_correction_text".into(), json!(user_corr));
            }
            task_obj.insert("messages".into(), Value::Array(trimmed));
            task_obj.insert("tools".into(), Value::Array(pruned));
            task_obj.insert("max_tokens".into(), json!(max_tokens));

            *kind_counts.entry(episode_kind).or_insert(0) += 1;
            if let Some(primary_tool) = resp_tcs.first() {
                *tool_usage_in_dreams.entry(primary_tool.clone()).or_insert(0) += 1;
            }
            dreams.push(Value::Object(task_obj));
            true
        })?;
    }

    // Optional model-driven self-distillation step (skills + hindsight teacher notes)
    if args.self_distill && !dreams.is_empty() {
        let (enriched, _stats) = run_self_distill(dreams, &args.self_distill_cfg)?;
        dreams = enriched;
        if dreams.len() > args.max_tasks {
            dreams.truncate(args.max_tasks);
        }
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

    let denom = dreams
        .iter()
        .filter(|d| !d["tools"].as_array().map_or(true, |a| a.is_empty()))
        .count()
        .max(1) as f64;
    let avg_before = if pruned_tools_after > 0 {
        pruned_tools_before as f64 / denom
    } else {
        0.0
    };
    let avg_after = if pruned_tools_after > 0 {
        pruned_tools_after as f64 / denom
    } else {
        0.0
    };

    println!(
        "[tsuki-distill] Extracted {} dream episodes (scanned {} lines across {} files in {:.2}s)",
        dreams.len(),
        scanned_lines,
        files.len(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "[tsuki-distill] Episode kinds: {:?} | Unique tools: {} | Tool pruning: {:.1} -> {:.1} | Inferred expected_tool: {}",
        kind_counts,
        tool_usage_in_dreams.len(),
        avg_before,
        avg_after,
        expected_tool_count
    );
    println!("[tsuki-distill] Wrote -> {}", args.out_jsonl.display());
    Ok(dreams.len())
}
