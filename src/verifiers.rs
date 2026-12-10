//! Pure-Rust deterministic RLVR verifiers (100% parity with Python `tsuki/verifiers/`):
//! - `AntiLoopVerifier`: verbatim line repeats, trailing window repeats, paraphrased Jaccard spirals, max_tokens stall
//! - `ToolSchemaVerifier`: OpenAI `tool_calls` + inline `<tool_call>` JSON/XML parser & schema validator
//! - `CodeSandboxVerifier`: isolated `rustc --test` & `python -I` execution with hard timeouts

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Completion {
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<Value>,
    pub finish_reason: String,
    pub completion_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewardResult {
    pub score: f64,
    pub passed: bool,
    pub breakdown: BTreeMap<String, f64>,
    pub reason: String,
}

pub fn completion_full_text(c: &Completion) -> String {
    if !c.reasoning_content.is_empty() && !c.content.is_empty() {
        format!("{}\n{}", c.reasoning_content, c.content)
    } else if !c.reasoning_content.is_empty() {
        c.reasoning_content.clone()
    } else {
        c.content.clone()
    }
}

/// Helper: take last `max_chars` Unicode scalar values from `s` safely.
fn tail_chars(s: &str, max_chars: usize) -> &str {
    let total = s.chars().count();
    if total <= max_chars {
        return s;
    }
    let skip = total - max_chars;
    match s.char_indices().nth(skip) {
        Some((idx, _)) => &s[idx..],
        None => s,
    }
}

/// Detects exact verbatim repeats and paraphrased circular thinking spirals.
pub fn detect_loop_details(text: &str) -> (bool, String) {
    if text.chars().count() < 200 {
        return (false, String::new());
    }

    // 1. Exact repeated lines (>= 36 chars repeated >= 4 times)
    let mut line_counts: HashMap<&str, usize> = HashMap::new();
    for raw in text.lines() {
        let s = raw.trim();
        if s.chars().count() >= 36 {
            let c = line_counts.entry(s).or_insert(0);
            *c += 1;
            if *c >= 4 {
                return (true, format!("exact_line_repeat(x{c})"));
            }
        }
    }

    // 2. Trailing window repeat (80-char slice appearing >= 4 times in last 4096 chars)
    let tail = tail_chars(text, 4096);
    let tail_chars_vec: Vec<(usize, char)> = tail.char_indices().collect();
    let tlen = tail_chars_vec.len();
    if tlen >= 320 {
        let b0 = tail_chars_vec[tlen - 100].0;
        let b1 = tail_chars_vec[tlen - 20].0;
        let needle = &tail[b0..b1];
        if needle.trim().chars().count() >= 36 && tail.matches(needle).count() >= 4 {
            return (true, "tail_window_repeat".to_string());
        }
    }

    // 3. Paraphrased sentence spiral: high Jaccard overlap among recent sentences
    let recent_text = tail_chars(text, 3000);
    let mut sents: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut prev_punct = false;
    for ch in recent_text.chars() {
        if prev_punct && ch.is_whitespace() {
            let st = cur.trim();
            if st.chars().count() >= 30 {
                sents.push(st.to_lowercase());
            }
            cur.clear();
            prev_punct = false;
            continue;
        }
        cur.push(ch);
        prev_punct = matches!(ch, '.' | '!' | '?' | '。' | '\n');
    }
    let st = cur.trim();
    if st.chars().count() >= 30 {
        sents.push(st.to_lowercase());
    }

    if sents.len() >= 8 {
        let start = sents.len().saturating_sub(10);
        let tok_sets: Vec<HashSet<String>> = sents[start..]
            .iter()
            .map(|s| {
                let mut set = HashSet::new();
                let mut tok = String::new();
                for ch in s.chars() {
                    if ch.is_ascii_alphanumeric() || ch == '_' {
                        tok.push(ch);
                    } else if !tok.is_empty() {
                        set.insert(std::mem::take(&mut tok));
                    }
                }
                if !tok.is_empty() {
                    set.insert(tok);
                }
                set
            })
            .collect();

        let mut high_sim = 0usize;
        for i in 0..tok_sets.len() {
            if tok_sets[i].len() < 5 {
                continue;
            }
            for j in (i + 1)..tok_sets.len() {
                if tok_sets[j].len() < 5 {
                    continue;
                }
                let inter = tok_sets[i].intersection(&tok_sets[j]).count();
                let union = tok_sets[i].len() + tok_sets[j].len() - inter;
                if union > 0 && (inter as f64 / union as f64) >= 0.78 {
                    high_sim += 1;
                }
            }
        }
        if high_sim >= 6 {
            return (true, format!("thinking_spiral(pairs={high_sim})"));
        }
    }

    (false, String::new())
}

pub fn score_anti_loop(completion: &Completion) -> RewardResult {
    let full = completion_full_text(completion);
    let (is_loop, reason) = detect_loop_details(&full);
    let hit_len = completion.finish_reason == "length";
    let mut bd = BTreeMap::new();
    if is_loop {
        bd.insert("anti_loop".into(), -0.5);
        return RewardResult {
            score: -0.5,
            passed: false,
            breakdown: bd,
            reason,
        };
    }
    if hit_len {
        bd.insert("anti_loop".into(), -0.15);
        return RewardResult {
            score: -0.15,
            passed: false,
            breakdown: bd,
            reason: "hit_max_tokens".into(),
        };
    }
    bd.insert("anti_loop".into(), 0.0);
    RewardResult {
        score: 0.0,
        passed: true,
        breakdown: bd,
        reason: "clean".into(),
    }
}

// ---------------------------------------------------------------------------
// ToolSchemaVerifier
// ---------------------------------------------------------------------------

fn check_json_type(val: &Value, expected_type: &str) -> bool {
    match expected_type {
        "string" => val.is_string(),
        "integer" => val.as_i64().is_some() || val.as_u64().is_some(),
        "number" => val.is_number(),
        "boolean" => val.is_boolean(),
        "array" => val.is_array(),
        "object" => val.is_object(),
        _ => true,
    }
}

/// Extracts `(name, parsed_args_map_or_None)` from OpenAI `tool_calls` or inline XML `<tool_call>`.
pub fn extract_tool_calls(completion: &Completion) -> Vec<(String, Option<Map<String, Value>>)> {
    let mut out = Vec::new();
    if !completion.tool_calls.is_empty() {
        for tc in &completion.tool_calls {
            let Some(obj) = tc.as_object() else { continue };
            let fn_obj = obj.get("function").and_then(|v| v.as_object());
            let name = fn_obj
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let raw_args = fn_obj.and_then(|f| f.get("arguments"));
            match raw_args {
                Some(Value::Object(m)) => out.push((name, Some(m.clone()))),
                Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
                    Ok(Value::Object(m)) => out.push((name, Some(m))),
                    _ => out.push((name, None)),
                },
                _ => out.push((name, None)),
            }
        }
        return out;
    }

    // Fallback: inline `<tool_call>...</tool_call>` blocks
    let mut rest = completion.content.as_str();
    while let Some(s_idx) = find_ascii_ci(rest, "<tool_call>") {
        let after = &rest[s_idx + "<tool_call>".len()..];
        let Some(e_idx) = find_ascii_ci(after, "</tool_call>") else {
            break;
        };
        let blk = after[..e_idx].trim();
        rest = &after[e_idx + "</tool_call>".len()..];

        if blk.starts_with('{') {
            match serde_json::from_str::<Value>(blk) {
                Ok(Value::Object(obj)) => {
                    if let Some(name) = obj.get("name").and_then(|v| v.as_str()) {
                        let args = obj.get("arguments").and_then(|v| v.as_object()).cloned();
                        out.push((name.to_string(), args));
                        continue;
                    }
                }
                _ => {
                    out.push((String::new(), None));
                    continue;
                }
            }
        }

        // XML `<function=NAME>...<parameter=K>V</parameter>...</function>`
        if let Some(fn_s) = find_ascii_ci(blk, "<function=") {
            let f_after = &blk[fn_s + "<function=".len()..];
            if let Some(gt) = f_after.find('>') {
                let fname = f_after[..gt].trim().to_string();
                let body_all = &f_after[gt + 1..];
                let body = match find_ascii_ci(body_all, "</function>") {
                    Some(fe) => &body_all[..fe],
                    None => body_all,
                };
                let mut params = Map::new();
                let mut p_rest = body;
                while let Some(ps) = find_ascii_ci(p_rest, "<parameter=") {
                    let pa = &p_rest[ps + "<parameter=".len()..];
                    let Some(pgt) = pa.find('>') else { break };
                    let pk = pa[..pgt].trim().to_string();
                    let pv_all = &pa[pgt + 1..];
                    let Some(pe) = find_ascii_ci(pv_all, "</parameter>") else {
                        break;
                    };
                    let pv_s = pv_all[..pe].trim();
                    let val = serde_json::from_str::<Value>(pv_s)
                        .unwrap_or_else(|_| Value::String(pv_s.to_string()));
                    params.insert(pk, val);
                    p_rest = &pv_all[pe + "</parameter>".len()..];
                }
                out.push((fname, Some(params)));
            }
        }
    }
    out
}

fn find_ascii_ci(haystack: &str, needle_lower: &str) -> Option<usize> {
    let hb = haystack.as_bytes();
    let nb = needle_lower.as_bytes();
    if nb.is_empty() || nb.len() > hb.len() {
        return None;
    }
    for i in 0..=(hb.len() - nb.len()) {
        let mut ok = true;
        for j in 0..nb.len() {
            if hb[i + j].to_ascii_lowercase() != nb[j] {
                ok = false;
                break;
            }
        }
        if ok {
            return Some(i);
        }
    }
    None
}

pub fn score_tool_schema(task: &Value, completion: &Completion) -> RewardResult {
    let mut schemas: HashMap<String, Value> = HashMap::new();
    if let Some(tools) = task.get("tools").and_then(|v| v.as_array()) {
        for t in tools {
            let fn_v = t.get("function").filter(|v| v.is_object()).unwrap_or(t);
            if let Some(name) = fn_v.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
            {
                schemas.insert(
                    name.to_string(),
                    fn_v.get("parameters").cloned().unwrap_or(Value::Object(Map::new())),
                );
            }
        }
    }

    let expected_tool = task.get("expected_tool").and_then(|v| v.as_str());
    let expected_args = task.get("expected_args").and_then(|v| v.as_object());
    let require_tool_call = task
        .get("require_tool_call")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let calls = extract_tool_calls(completion);

    let mk = |score: f64, passed: bool, reason: String| {
        let mut bd = BTreeMap::new();
        bd.insert("tool".into(), score);
        RewardResult {
            score,
            passed,
            breakdown: bd,
            reason,
        }
    };

    if calls.is_empty() {
        if expected_tool.is_none() && !require_tool_call {
            return mk(1.0, true, "no_tool_needed".into());
        }
        return mk(0.0, false, "missing_tool_call".into());
    }

    let mut best = &calls[0];
    if let Some(exp) = expected_tool {
        for c in &calls {
            if c.0 == exp {
                best = c;
                break;
            }
        }
    }
    let (name, args_opt) = best;

    if name.is_empty() || (!schemas.is_empty() && !schemas.contains_key(name)) {
        return mk(0.1, false, format!("unknown_tool:{name}"));
    }
    let Some(args) = args_opt else {
        return mk(0.2, false, "invalid_json_args".into());
    };

    let mut pts = 0.35;
    let empty_obj = Value::Object(Map::new());
    let schema = schemas.get(name).unwrap_or(&empty_obj);
    let required: Vec<&str> = schema
        .get("required")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_str()).collect())
        .unwrap_or_default();
    let props = schema.get("properties").and_then(|v| v.as_object());

    let missing_req: Vec<&str> = required
        .into_iter()
        .filter(|r| !args.contains_key(*r))
        .collect();
    if !missing_req.is_empty() {
        return mk(pts, false, format!("missing_required:{}", missing_req.join(",")));
    }
    pts += 0.25;

    let mut bad_types: Vec<String> = Vec::new();
    if let Some(props_m) = props {
        for (k, v) in args {
            if let Some(et) = props_m
                .get(k)
                .and_then(|p| p.get("type"))
                .and_then(|t| t.as_str())
            {
                if !check_json_type(v, et) {
                    bad_types.push(k.clone());
                }
            }
        }
    }
    if !bad_types.is_empty() {
        return mk(pts, false, format!("bad_type:{}", bad_types.join(",")));
    }
    pts += 0.15;

    if let Some(exp) = expected_tool {
        if name != exp {
            return mk(pts * 0.5, false, format!("wrong_tool:{name}!={exp}"));
        }
    }

    if let Some(exp_args) = expected_args.filter(|m| !m.is_empty()) {
        let mut matched = 0usize;
        for (ek, ev) in exp_args {
            if let Some(got) = args.get(ek) {
                let eq = got == ev
                    || match (ev.as_str(), got.as_str()) {
                        (Some(es), Some(gs)) => gs.to_lowercase().contains(&es.to_lowercase()),
                        _ => false,
                    };
                if eq {
                    matched += 1;
                }
            }
        }
        let frac = matched as f64 / exp_args.len() as f64;
        let total = ((pts + 0.25 * frac) * 10000.0).round() / 10000.0;
        let ok = matched == exp_args.len();
        return mk(
            if ok { 1.0 } else { total },
            ok,
            if ok {
                "ok".into()
            } else {
                format!("args_matched:{matched}/{}", exp_args.len())
            },
        );
    }

    mk(1.0, true, "schema_valid".into())
}

// ---------------------------------------------------------------------------
// CodeSandboxVerifier
// ---------------------------------------------------------------------------

/// Extracts the last matching fenced code block using line-anchored ``` fences
/// (never broken by Rust `/// ``` ` doc-test fences inside the block!).
pub fn extract_code(text: &str, lang: &str) -> String {
    let preferred_tags: &[&str] = if lang == "python" {
        &["python", "py"]
    } else {
        &["rust", "rs"]
    };
    let mut lang_blocks: Vec<String> = Vec::new();
    let mut any_blocks: Vec<String> = Vec::new();

    let mut in_fence = false;
    let mut cur_tag = String::new();
    let mut cur_lines: Vec<&str> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if !in_fence {
            if let Some(after) = trimmed.strip_prefix("```") {
                let tag = after.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
                in_fence = true;
                cur_tag = tag;
                cur_lines.clear();
            }
        } else if trimmed == "```" {
            let code = cur_lines.join("\n").trim().to_string();
            if preferred_tags.contains(&cur_tag.as_str()) {
                lang_blocks.push(code.clone());
            }
            if cur_tag.is_empty() || matches!(cur_tag.as_str(), "python" | "py" | "rust" | "rs") {
                any_blocks.push(code);
            }
            in_fence = false;
            cur_tag.clear();
            cur_lines.clear();
        } else {
            cur_lines.push(line);
        }
    }

    if let Some(last) = lang_blocks.pop() {
        return last;
    }
    if let Some(last) = any_blocks.pop() {
        return last;
    }
    text.trim().to_string()
}

fn resolve_python_exe() -> String {
    if let Ok(p) = std::env::var("TSUKI_PYTHON") {
        if !p.trim().is_empty() && PathBuf::from(&p).exists() {
            return p;
        }
    }
    if cfg!(windows) {
        // Avoid WindowsApps pymanager stub when running with a minimal env: pick a real python.exe!
        if let Some(path_var) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&path_var) {
                let cand = dir.join("python.exe");
                if cand.is_file() {
                    let s = cand.to_string_lossy();
                    if !s.to_ascii_lowercase().contains("windowsapps") {
                        return s.into_owned();
                    }
                }
            }
        }
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let py_root = PathBuf::from(&local).join("Python");
            if let Ok(rd) = fs::read_dir(&py_root) {
                let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
                dirs.sort();
                dirs.reverse();
                for d in dirs {
                    let cand = d.join("python.exe");
                    if cand.is_file() {
                        return cand.to_string_lossy().into_owned();
                    }
                }
            }
        }
        "python".to_string()
    } else {
        "python3".to_string()
    }
}

fn minimal_env(for_rust: bool) -> Vec<(String, String)> {
    let mut keep: HashSet<&str> = [
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "PATHEXT",
        "COMSPEC",
        "HOME",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
    ]
    .into_iter()
    .collect();
    if for_rust {
        for k in [
            "ALLUSERSPROFILE",
            "PROGRAMDATA",
            "PROGRAMFILES",
            "PROGRAMFILES(X86)",
            "PROGRAMW6432",
            "COMMONPROGRAMFILES",
            "COMMONPROGRAMFILES(X86)",
            "COMMONPROGRAMW6432",
            "SYSTEMDRIVE",
            "LOCALAPPDATA",
            "APPDATA",
            "RUSTUP_HOME",
            "CARGO_HOME",
            "NUMBER_OF_PROCESSORS",
            "INCLUDE",
            "LIB",
            "VCINSTALLDIR",
        ] {
            keep.insert(k);
        }
    }
    std::env::vars()
        .filter(|(k, _)| keep.contains(k.to_ascii_uppercase().as_str()))
        .collect()
}

struct CmdOutput {
    code: i32,
    stdout: String,
    stderr: String,
    timed_out: bool,
}

fn run_with_timeout(
    prog: &str,
    args: &[&str],
    cwd: &PathBuf,
    for_rust: bool,
    timeout: Duration,
) -> Result<CmdOutput, String> {
    let mut cmd = Command::new(prog);
    cmd.args(args)
        .current_dir(cwd)
        .env_clear()
        .envs(minimal_env(for_rust))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| format!("{prog}: {e}"))?;
    let mut out_pipe = child.stdout.take();
    let mut err_pipe = child.stderr.take();

    let out_thr = std::thread::spawn(move || {
        let mut s = Vec::new();
        if let Some(mut p) = out_pipe.take() {
            let _ = p.read_to_end(&mut s);
        }
        String::from_utf8_lossy(&s).into_owned()
    });
    let err_thr = std::thread::spawn(move || {
        let mut s = Vec::new();
        if let Some(mut p) = err_pipe.take() {
            let _ = p.read_to_end(&mut s);
        }
        String::from_utf8_lossy(&s).into_owned()
    });

    let start = Instant::now();
    let mut timed_out = false;
    let exit_code = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st.code().unwrap_or(-1),
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    timed_out = true;
                    break -1;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                let _ = child.kill();
                return Err(format!("wait {prog}: {e}"));
            }
        }
    };

    let stdout = out_thr.join().unwrap_or_default();
    let stderr = err_thr.join().unwrap_or_default();
    Ok(CmdOutput {
        code: exit_code,
        stdout,
        stderr,
        timed_out,
    })
}

fn make_temp_dir(prefix: &str) -> Result<PathBuf, String> {
    let pid = std::process::id();
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("{prefix}_{pid}_{id}"));
    fs::create_dir_all(&dir).map_err(|e| format!("create temp dir: {e}"))?;
    Ok(dir)
}

pub fn score_code_sandbox(task: &Value, completion: &Completion, timeout_secs: u64) -> RewardResult {
    let lang = task
        .get("language")
        .and_then(|v| v.as_str())
        .unwrap_or("python")
        .to_ascii_lowercase();
    let tests = task
        .get("tests")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let code = extract_code(&completion.content, &lang);
    if code.is_empty() {
        let mut bd = BTreeMap::new();
        bd.insert("code".into(), 0.0);
        return RewardResult {
            score: 0.0,
            passed: false,
            breakdown: bd,
            reason: "empty_code".into(),
        };
    }

    match lang.as_str() {
        "python" => verify_python(&code, tests, Duration::from_secs(timeout_secs)),
        "rust" => verify_rust(&code, tests, Duration::from_secs(timeout_secs)),
        other => {
            let mut bd = BTreeMap::new();
            bd.insert("code".into(), 0.0);
            RewardResult {
                score: 0.0,
                passed: false,
                breakdown: bd,
                reason: format!("unsupported_lang:{other}"),
            }
        }
    }
}

fn verify_python(code: &str, tests: &str, timeout: Duration) -> RewardResult {
    let Ok(td) = make_temp_dir("tsuki_py") else {
        return RewardResult {
            score: 0.0,
            passed: false,
            breakdown: BTreeMap::new(),
            reason: "tempdir_err".into(),
        };
    };
    let res = (|| -> RewardResult {
        let sol_path = td.join("solution.py");
        let _ = fs::write(&sol_path, format!("{code}\n"));

        // 1. Syntax / compile check (+0.2 partial credit)
        let syn_path = td.join("check_syn.py");
        let _ = fs::write(
            &syn_path,
            "import sys\nsrc = open('solution.py', encoding='utf-8').read()\ncompile(src, 'solution.py', 'exec')\n",
        );
        let syn_s = syn_path.to_string_lossy().into_owned();
        let py_prog = resolve_python_exe();
        match run_with_timeout(&py_prog, &["-I", &syn_s], &td, false, timeout) {
            Ok(o) if o.code != 0 => {
                let tail = o
                    .stderr
                    .lines()
                    .rev()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("syntax_error");
                let mut bd = BTreeMap::new();
                bd.insert("compile".into(), 0.0);
                bd.insert("tests".into(), 0.0);
                return RewardResult {
                    score: 0.0,
                    passed: false,
                    breakdown: bd,
                    reason: format!("syntax_error:{}", tail.chars().take(120).collect::<String>()),
                };
            }
            Err(e) => {
                return RewardResult {
                    score: 0.0,
                    passed: false,
                    breakdown: BTreeMap::new(),
                    reason: format!("python_err:{e}"),
                };
            }
            _ => {}
        }

        if tests.is_empty() {
            let mut bd = BTreeMap::new();
            bd.insert("compile".into(), 0.2);
            bd.insert("tests".into(), 0.8);
            return RewardResult {
                score: 1.0,
                passed: true,
                breakdown: bd,
                reason: "compiled".into(),
            };
        }

        let runner = format!(
            "import sys, traceback\nsys.path.insert(0, '.')\nfrom solution import *\n{tests}\nprint('__TSUKI_PASS__')\n"
        );
        let test_path = td.join("run_tests.py");
        let _ = fs::write(&test_path, runner);
        let test_s = test_path.to_string_lossy().into_owned();
        match run_with_timeout(&py_prog, &["-I", &test_s], &td, false, timeout) {
            Ok(o) if o.timed_out => {
                let mut bd = BTreeMap::new();
                bd.insert("compile".into(), 0.2);
                bd.insert("tests".into(), -0.1);
                RewardResult {
                    score: 0.1,
                    passed: false,
                    breakdown: bd,
                    reason: "timeout".into(),
                }
            }
            Ok(o) if o.code == 0 && o.stdout.contains("__TSUKI_PASS__") => {
                let mut bd = BTreeMap::new();
                bd.insert("compile".into(), 0.2);
                bd.insert("tests".into(), 0.8);
                RewardResult {
                    score: 1.0,
                    passed: true,
                    breakdown: bd,
                    reason: "all_tests_passed".into(),
                }
            }
            Ok(o) => {
                let src = if !o.stderr.trim().is_empty() {
                    &o.stderr
                } else {
                    &o.stdout
                };
                let tail = src
                    .lines()
                    .rev()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("failed");
                let mut bd = BTreeMap::new();
                bd.insert("compile".into(), 0.2);
                bd.insert("tests".into(), 0.0);
                RewardResult {
                    score: 0.2,
                    passed: false,
                    breakdown: bd,
                    reason: format!("test_failed:{}", tail.chars().take(120).collect::<String>()),
                }
            }
            Err(e) => RewardResult {
                score: 0.0,
                passed: false,
                breakdown: BTreeMap::new(),
                reason: format!("python_err:{e}"),
            },
        }
    })();
    let _ = fs::remove_dir_all(&td);
    res
}

fn verify_rust(code: &str, tests: &str, timeout: Duration) -> RewardResult {
    let Ok(td) = make_temp_dir("tsuki_rs") else {
        return RewardResult {
            score: 0.0,
            passed: false,
            breakdown: BTreeMap::new(),
            reason: "tempdir_err".into(),
        };
    };
    let res = (|| -> RewardResult {
        let src = td.join("main.rs");
        let exe = td.join(if cfg!(windows) { "test_bin.exe" } else { "test_bin" });
        let _ = fs::write(&src, format!("{code}\n\n{tests}\n"));
        let src_s = src.to_string_lossy().into_owned();
        let exe_s = exe.to_string_lossy().into_owned();

        match run_with_timeout("rustc", &["--test", &src_s, "-o", &exe_s], &td, true, timeout * 2) {
            Ok(o) if o.timed_out => {
                let mut bd = BTreeMap::new();
                bd.insert("compile".into(), 0.0);
                return RewardResult {
                    score: 0.0,
                    passed: false,
                    breakdown: bd,
                    reason: "rustc:timeout".into(),
                };
            }
            Ok(o) if o.code != 0 => {
                let src_err = if !o.stderr.trim().is_empty() {
                    &o.stderr
                } else {
                    &o.stdout
                };
                let head = src_err
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("compile_failed");
                let mut bd = BTreeMap::new();
                bd.insert("compile".into(), 0.0);
                bd.insert("tests".into(), 0.0);
                return RewardResult {
                    score: 0.0,
                    passed: false,
                    breakdown: bd,
                    reason: format!("compile_failed:{}", head.chars().take(120).collect::<String>()),
                };
            }
            Err(e) => {
                let mut bd = BTreeMap::new();
                bd.insert("compile".into(), 0.0);
                return RewardResult {
                    score: 0.0,
                    passed: false,
                    breakdown: bd,
                    reason: format!("rustc:{e}"),
                };
            }
            _ => {}
        }

        match run_with_timeout(&exe_s, &[], &td, false, timeout) {
            Ok(o) if o.timed_out => {
                let mut bd = BTreeMap::new();
                bd.insert("compile".into(), 0.2);
                bd.insert("tests".into(), -0.1);
                RewardResult {
                    score: 0.1,
                    passed: false,
                    breakdown: bd,
                    reason: "timeout".into(),
                }
            }
            Ok(o) if o.code == 0 => {
                let mut bd = BTreeMap::new();
                bd.insert("compile".into(), 0.2);
                bd.insert("tests".into(), 0.8);
                RewardResult {
                    score: 1.0,
                    passed: true,
                    breakdown: bd,
                    reason: "all_tests_passed".into(),
                }
            }
            _ => {
                let mut bd = BTreeMap::new();
                bd.insert("compile".into(), 0.2);
                bd.insert("tests".into(), 0.0);
                RewardResult {
                    score: 0.2,
                    passed: false,
                    breakdown: bd,
                    reason: "test_failed".into(),
                }
            }
        }
    })();
    let _ = fs::remove_dir_all(&td);
    res
}

/// Extracts the last balanced `\boxed{...}` from `text`, if any.
fn extract_last_boxed(text: &str) -> Option<String> {
    let idx = text.rfind("\\boxed{")?;
    let bytes = text.as_bytes();
    let mut i = idx + "\\boxed{".len();
    let mut depth = 1usize;
    let start = i;
    while i < bytes.len() && depth > 0 {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return Some(text[start..i].trim().to_string());
        }
        i += 1;
    }
    None
}

fn normalize_math_str(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    for pat in ["\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "$", " "] {
        s = s.replace(pat, "");
    }
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac");
    // Strip outer \text{...} or \mathrm{...}
    for pfx in ["\\text{", "\\mathrm{", "\\textbf{"] {
        if let Some(rest) = s.strip_prefix(pfx) {
            if let Some(inner) = rest.strip_suffix('}') {
                s = inner.to_string();
            }
        }
    }
    // Strip thousands commas inside plain numbers (e.g. "1,234" -> "1234"), keep coordinate pairs "(1,2)"
    if !s.contains('(') && !s.contains('[') && s.chars().all(|c| c.is_ascii_digit() || c == ',' || c == '-' || c == '.') {
        s = s.replace(',', "");
    }
    s.trim_end_matches('.').to_string()
}

fn parse_simple_rational(s: &str) -> Option<f64> {
    if let Ok(v) = s.parse::<f64>() {
        if v.is_finite() {
            return Some(v);
        }
    }
    // Handle \frac{a}{b} or -\frac{a}{b}
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else {
        (false, s)
    };
    if let Some(inner) = rest.strip_prefix("\\frac{") {
        let mut depth = 1usize;
        let mut split_at = None;
        for (i, ch) in inner.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        split_at = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(sp) = split_at {
            let num_s = &inner[..sp];
            let rem = &inner[sp + 1..];
            if let Some(den_s) = rem.strip_prefix('{').and_then(|x| x.strip_suffix('}')) {
                if let (Ok(a), Ok(b)) = (num_s.parse::<f64>(), den_s.parse::<f64>()) {
                    if b.abs() > 1e-12 {
                        let v = a / b;
                        return Some(if neg { -v } else { v });
                    }
                }
            }
        }
    }
    if let Some((a, b)) = s.split_once('/') {
        if let (Ok(av), Ok(bv)) = (a.parse::<f64>(), b.parse::<f64>()) {
            if bv.abs() > 1e-12 {
                return Some(av / bv);
            }
        }
    }
    None
}

fn score_math_boxed(task: &Value, completion: &Completion) -> RewardResult {
    let expected = task
        .get("expected_answer")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let content = completion.content.trim();
    let extracted = extract_last_boxed(content).or_else(|| {
        // Fallback: last non-empty line after "Answer:" or "Final Answer:"
        for line in content.lines().rev() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if let Some(idx) = t.to_ascii_lowercase().rfind("answer:") {
                let tail = t[idx + 7..].trim().trim_matches('*').trim();
                if !tail.is_empty() {
                    return Some(tail.to_string());
                }
            }
        }
        None
    });
    let mut bd = BTreeMap::new();
    let Some(pred_raw) = extracted else {
        bd.insert("math".into(), 0.0);
        return RewardResult {
            score: 0.0,
            passed: false,
            breakdown: bd,
            reason: "no_boxed_answer".into(),
        };
    };
    let p_norm = normalize_math_str(&pred_raw);
    let e_norm = normalize_math_str(expected);
    let mut matched = !e_norm.is_empty() && p_norm.eq_ignore_ascii_case(&e_norm);
    if !matched {
        if let (Some(pv), Some(ev)) = (parse_simple_rational(&p_norm), parse_simple_rational(&e_norm)) {
            if (pv - ev).abs() <= 1e-6 * ev.abs().max(1.0) {
                matched = true;
            }
        }
    }
    bd.insert("math".into(), if matched { 1.0 } else { 0.0 });
    RewardResult {
        score: if matched { 1.0 } else { 0.0 },
        passed: matched,
        breakdown: bd,
        reason: if matched {
            "math_exact_match".into()
        } else {
            format!("math_mismatch:got={p_norm},exp={e_norm}")
        },
    }
}

fn extract_mcq_letter(content: &str) -> Option<char> {
    let clean_letter = |s: &str| -> Option<char> {
        let t = s.trim().trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | '$' | '*' | '.' | ' '));
        let mut chars = t.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            let u = c.to_ascii_uppercase();
            if ('A'..='J').contains(&u) {
                return Some(u);
            }
        }
        // e.g. "\text{B}"
        let norm = normalize_math_str(t);
        let mut nc = norm.chars();
        if let (Some(c), None) = (nc.next(), nc.next()) {
            let u = c.to_ascii_uppercase();
            if ('A'..='J').contains(&u) {
                return Some(u);
            }
        }
        None
    };
    if let Some(b) = extract_last_boxed(content) {
        if let Some(c) = clean_letter(&b) {
            return Some(c);
        }
        // e.g. "\boxed{(B) ...}"
        if let Some(first) = b.chars().find(|c| ('A'..='J').contains(&c.to_ascii_uppercase())) {
            return Some(first.to_ascii_uppercase());
        }
    }
    for line in content.lines().rev() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let lc = t.to_ascii_lowercase();
        for pat in ["answer is ", "answer:", "choice:", "option "] {
            if let Some(pos) = lc.rfind(pat) {
                let tail = t[pos + pat.len()..].trim();
                for tok in tail.split_whitespace().take(2) {
                    if let Some(c) = clean_letter(tok) {
                        return Some(c);
                    }
                }
            }
        }
        if let Some(c) = clean_letter(t) {
            return Some(c);
        }
    }
    None
}

fn score_mcq_letter(task: &Value, completion: &Completion) -> RewardResult {
    let expected = task
        .get("expected_answer")
        .and_then(|v| v.as_str())
        .and_then(|s| s.trim().chars().next())
        .map(|c| c.to_ascii_uppercase());
    let mut bd = BTreeMap::new();
    let pred = extract_mcq_letter(&completion.content);
    let matched = expected.is_some() && pred == expected;
    bd.insert("mcq".into(), if matched { 1.0 } else { 0.0 });
    RewardResult {
        score: if matched { 1.0 } else { 0.0 },
        passed: matched,
        breakdown: bd,
        reason: if matched {
            "mcq_match".into()
        } else {
            format!("mcq_mismatch:got={:?},exp={:?}", pred, expected)
        },
    }
}

/// Scores a rollout using the task's primary verifier + always-on anti-loop modifier.
pub fn score_completion(task: &Value, completion: &Completion) -> RewardResult {
    let vtype = task
        .get("verifier")
        .and_then(|v| v.as_str())
        .unwrap_or("code_sandbox")
        .to_ascii_lowercase();

    let primary = match vtype.as_str() {
        "code_sandbox" => score_code_sandbox(task, completion, 12),
        "tool_schema" => score_tool_schema(task, completion),
        "math_boxed" => score_math_boxed(task, completion),
        "mcq_letter" => score_mcq_letter(task, completion),
        "anti_loop" => {
            let mut bd = BTreeMap::new();
            bd.insert("base".into(), 1.0);
            RewardResult {
                score: 1.0,
                passed: true,
                breakdown: bd,
                reason: "anti_loop_only".into(),
            }
        }
        other => RewardResult {
            score: 0.0,
            passed: false,
            breakdown: BTreeMap::new(),
            reason: format!("unknown_verifier:{other}"),
        },
    };

    let loop_res = score_anti_loop(completion);
    let mut bd = primary.breakdown;
    for (k, v) in loop_res.breakdown {
        bd.insert(k, v);
    }
    let total = ((primary.score + loop_res.score) * 10000.0).round() / 10000.0;
    let passed = primary.passed && loop_res.passed;
    let reason = if loop_res.passed {
        primary.reason
    } else {
        format!("{}+{}", primary.reason, loop_res.reason)
    };
    RewardResult {
        score: total,
        passed,
        breakdown: bd,
        reason,
    }
}
