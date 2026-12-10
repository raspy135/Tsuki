//! Concurrent pure-Rust rollout collector (`tsuki collect`) and deterministic evaluator (`tsuki eval`).
//!
//! Talks to any OpenAI-compatible inference server (SmallTide, vLLM, SGLang, llama-server, Ollama)
//! via `http_client` and scores completions with pure-Rust RLVR verifiers (`verifiers.rs`).

use crate::http_client::http_post_json;
use crate::verifiers::{completion_full_text, detect_loop_details, score_completion, Completion};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct CollectArgs {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub tasks_files: Vec<PathBuf>,
    pub out_jsonl: PathBuf,
    pub group_size: usize,
    pub concurrency: usize,
    pub max_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub timeout_secs: u64,
    pub base_seed: u64,
    pub limit: usize,
    pub enable_thinking: Option<bool>,
}

impl Default for CollectArgs {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8001".into(),
            model: "inkling-2-mini".into(),
            api_key: None,
            tasks_files: vec![PathBuf::from(
                r"C:\Users\raspb\git\tsuki\tasks\night1_hard_coding_tool.jsonl",
            )],
            out_jsonl: PathBuf::from(r"C:\Users\raspb\git\tsuki\data\rollouts_latest.jsonl"),
            group_size: 4,
            concurrency: 2,
            max_tokens: 8192,
            temperature: 0.7,
            top_p: 0.95,
            timeout_secs: 240,
            base_seed: 1000,
            limit: 0,
            enable_thinking: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EvalArgs {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub tasks_jsonl: PathBuf,
    pub gate_jsonl: Option<PathBuf>,
    pub out_json: Option<PathBuf>,
    pub concurrency: usize,
    pub max_tokens: usize,
    pub timeout_secs: u64,
    pub limit: usize,
}

impl Default for EvalArgs {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8001".into(),
            model: "inkling-2-mini".into(),
            api_key: None,
            tasks_jsonl: PathBuf::from(
                r"C:\Users\raspb\git\tsuki\tasks\night1_hard_coding_tool.jsonl",
            ),
            gate_jsonl: Some(PathBuf::from(r"C:\Users\raspb\git\tsuki\tasks\eval_gate.jsonl")),
            out_json: None,
            concurrency: 2,
            max_tokens: 8192,
            timeout_secs: 240,
            limit: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RolloutSample {
    pub idx: usize,
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<Value>,
    pub finish_reason: String,
    pub reward: f64,
    pub passed: bool,
    pub reason: String,
    pub breakdown: BTreeMap<String, f64>,
    pub completion_tokens: usize,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RolloutGroup {
    pub task_id: String,
    pub verifier: String,
    pub messages: Vec<Value>,
    pub tools: Vec<Value>,
    pub samples: Vec<RolloutSample>,
}

pub fn load_tasks(paths: &[PathBuf], limit: usize) -> Result<Vec<Value>, Box<dyn std::error::Error>> {
    let mut tasks = Vec::new();
    for p in paths {
        if !p.exists() {
            eprintln!("[tsuki-collect] Warning: tasks file not found: {}", p.display());
            continue;
        }
        let f = File::open(p)?;
        for line in BufReader::new(f).lines() {
            let s = line?;
            let tr = s.trim();
            if tr.is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(tr)?;
            if v.is_object() {
                tasks.push(v);
            }
        }
    }
    if limit > 0 && tasks.len() > limit {
        tasks.truncate(limit);
    }
    Ok(tasks)
}

fn single_chat_call(
    base_url: &str,
    model: &str,
    api_key: Option<&str>,
    task: &Value,
    default_max_tokens: usize,
    default_temp: f64,
    top_p: f64,
    timeout_secs: u64,
    seed: u64,
    enable_thinking: Option<bool>,
) -> Result<(Completion, f64), String> {
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let max_tok = task
        .get("max_tokens")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(default_max_tokens);
    let temp = task
        .get("temperature")
        .and_then(|v| v.as_f64())
        .unwrap_or(default_temp);

    let mut payload = json!({
        "model": model,
        "messages": task.get("messages").cloned().unwrap_or_else(|| json!([])),
        "max_tokens": max_tok,
        "temperature": temp,
        "top_p": top_p,
        "stream": false,
        "seed": seed,
    });
    if let Some(tools) = task.get("tools").and_then(|v| v.as_array()) {
        if !tools.is_empty() {
            payload["tools"] = Value::Array(tools.clone());
        }
    }
    if let Some(et) = enable_thinking {
        payload["enable_thinking"] = Value::Bool(et);
    }

    let body = serde_json::to_vec(&payload).map_err(|e| format!("serialize payload: {e}"))?;
    let t0 = Instant::now();
    let resp = http_post_json(&url, &body, api_key, timeout_secs)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    if resp.status < 200 || resp.status >= 300 {
        let preview = String::from_utf8_lossy(&resp.body);
        return Err(format!(
            "HTTP {}: {}",
            resp.status,
            preview.chars().take(200).collect::<String>()
        ));
    }
    let data: Value =
        serde_json::from_slice(&resp.body).map_err(|e| format!("parse JSON response: {e}"))?;
    let choice = data
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first());
    let msg = choice.and_then(|c| c.get("message"));
    let usage = data.get("usage");

    let content = msg
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let reasoning_content = msg
        .and_then(|m| m.get("reasoning_content").or_else(|| m.get("reasoning")))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let tool_calls = msg
        .and_then(|m| m.get("tool_calls"))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let finish_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(|v| v.as_str())
        .unwrap_or("stop")
        .to_string();
    let completion_tokens = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;

    Ok((
        Completion {
            content,
            reasoning_content,
            tool_calls,
            finish_reason,
            completion_tokens,
        },
        ms,
    ))
}

pub fn collect_groups(args: &CollectArgs, tasks: &[Value]) -> Vec<RolloutGroup> {
    let g_size = args.group_size.max(1);
    let jobs: Vec<(usize, usize, u64)> = (0..tasks.len())
        .flat_map(|ti| (0..g_size).map(move |gi| (ti, gi, args.base_seed + (ti as u64) * 100 + gi as u64)))
        .collect();
    let total = jobs.len();
    let results: Arc<Mutex<Vec<Option<RolloutSample>>>> =
        Arc::new(Mutex::new(vec![None; total]));
    let cursor = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    let n_workers = args.concurrency.max(1).min(total.max(1));
    let t0 = Instant::now();

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            let jobs_ref = &jobs;
            let tasks_ref = tasks;
            let res_arc = Arc::clone(&results);
            let cur_arc = Arc::clone(&cursor);
            let done_arc = Arc::clone(&done);
            s.spawn(move || loop {
                let ji = cur_arc.fetch_add(1, Ordering::Relaxed);
                if ji >= total {
                    break;
                }
                let (ti, gi, seed) = jobs_ref[ji];
                let task = &tasks_ref[ti];
                let sample = match single_chat_call(
                    &args.base_url,
                    &args.model,
                    args.api_key.as_deref(),
                    task,
                    args.max_tokens,
                    args.temperature,
                    args.top_p,
                    args.timeout_secs,
                    seed,
                    args.enable_thinking,
                ) {
                    Ok((comp, ms)) => {
                        let rr = score_completion(task, &comp);
                        RolloutSample {
                            idx: gi,
                            content: comp.content,
                            reasoning_content: comp.reasoning_content,
                            tool_calls: comp.tool_calls,
                            finish_reason: comp.finish_reason,
                            reward: rr.score,
                            passed: rr.passed,
                            reason: rr.reason,
                            breakdown: rr.breakdown,
                            completion_tokens: comp.completion_tokens,
                            elapsed_ms: (ms * 10.0).round() / 10.0,
                        }
                    }
                    Err(e) => RolloutSample {
                        idx: gi,
                        content: String::new(),
                        reasoning_content: String::new(),
                        tool_calls: Vec::new(),
                        finish_reason: "error".into(),
                        reward: -1.0,
                        passed: false,
                        reason: format!("rollout_err:{e}"),
                        breakdown: BTreeMap::new(),
                        completion_tokens: 0,
                        elapsed_ms: 0.0,
                    },
                };

                {
                    let mut lock = res_arc.lock().unwrap();
                    lock[ji] = Some(sample);
                }
                let d = done_arc.fetch_add(1, Ordering::Relaxed) + 1;
                if d % g_size == 0 || d == total {
                    println!(
                        "[tsuki-collect] {d}/{total} completions ({:.1}s)",
                        t0.elapsed().as_secs_f64()
                    );
                }
            });
        }
    });

    let mut lock = results.lock().unwrap();
    let mut groups = Vec::with_capacity(tasks.len());
    for (ti, task) in tasks.iter().enumerate() {
        let mut samples = Vec::with_capacity(g_size);
        for gi in 0..g_size {
            let ji = ti * g_size + gi;
            if let Some(s) = lock[ji].take() {
                samples.push(s);
            }
        }
        groups.push(RolloutGroup {
            task_id: task
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("task_{ti:04}")),
            verifier: task
                .get("verifier")
                .and_then(|v| v.as_str())
                .unwrap_or("code_sandbox")
                .to_string(),
            messages: task
                .get("messages")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default(),
            tools: task
                .get("tools")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default(),
            samples,
        });
    }
    groups
}

pub fn run_collect(args: &CollectArgs) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let tasks = load_tasks(&args.tasks_files, args.limit)?;
    if tasks.is_empty() {
        return Err("No tasks loaded for collection!".into());
    }
    println!(
        "[tsuki-collect] Collecting G={} rollouts x {} tasks ({} completions) from {} (conc={}, temp={})",
        args.group_size,
        tasks.len(),
        tasks.len() * args.group_size,
        args.base_url,
        args.concurrency,
        args.temperature
    );

    let groups = collect_groups(args, &tasks);

    if let Some(parent) = args.out_jsonl.parent() {
        fs::create_dir_all(parent)?;
    }
    let f = File::create(&args.out_jsonl)?;
    let mut w = BufWriter::new(f);
    let mut var_groups = 0usize;
    let mut total_samples = 0usize;
    let mut total_passed = 0usize;

    for g in &groups {
        writeln!(w, "{}", serde_json::to_string(g)?)?;
        let n = g.samples.len();
        let n_pass = g.samples.iter().filter(|s| s.passed).count();
        let mean_r = g.samples.iter().map(|s| s.reward).sum::<f64>() / n.max(1) as f64;
        let var = g
            .samples
            .iter()
            .map(|s| (s.reward - mean_r).powi(2))
            .sum::<f64>()
            / n.max(1) as f64;
        let has_var = var.sqrt() >= 1e-3 && n_pass > 0;
        if has_var {
            var_groups += 1;
        }
        total_samples += n;
        total_passed += n_pass;
        println!(
            "  {:28} ({:12}) | pass={}/{} | mean_rew={:+.3} | std={:.3}{}",
            g.task_id,
            g.verifier,
            n_pass,
            n,
            mean_r,
            var.sqrt(),
            if has_var { "  <-- DREAM VAR" } else { "" }
        );
    }
    w.flush()?;

    println!(
        "[tsuki-collect] Done in {:.1}s | pass={}/{} ({:.1}%) | dream-ready variance groups={}/{} | wrote -> {}",
        t0.elapsed().as_secs_f64(),
        total_passed,
        total_samples,
        100.0 * total_passed as f64 / total_samples.max(1) as f64,
        var_groups,
        groups.len(),
        args.out_jsonl.display()
    );
    Ok(())
}

fn eval_suite(
    suite_name: &str,
    path: &Path,
    args: &EvalArgs,
) -> Result<Value, Box<dyn std::error::Error>> {
    let tasks = load_tasks(&[path.to_path_buf()], args.limit)?;
    println!("\n=== Suite: {suite_name} ({} tasks) ===", tasks.len());
    let t0 = Instant::now();
    let c_args = CollectArgs {
        base_url: args.base_url.clone(),
        model: args.model.clone(),
        api_key: args.api_key.clone(),
        tasks_files: vec![path.to_path_buf()],
        out_jsonl: PathBuf::new(),
        group_size: 1,
        concurrency: args.concurrency,
        max_tokens: args.max_tokens,
        temperature: 0.0,
        top_p: 1.0,
        timeout_secs: args.timeout_secs,
        base_seed: 9000,
        limit: args.limit,
        enable_thinking: None,
    };
    let groups = collect_groups(&c_args, &tasks);
    let elapsed = t0.elapsed().as_secs_f64();

    let mut passed = 0usize;
    let mut loops = 0usize;
    let mut max_tok = 0usize;
    let mut rew_sum = 0.0f64;
    let mut rows = Vec::with_capacity(groups.len());

    for g in &groups {
        let s = &g.samples[0];
        let comp = Completion {
            content: s.content.clone(),
            reasoning_content: s.reasoning_content.clone(),
            tool_calls: s.tool_calls.clone(),
            finish_reason: s.finish_reason.clone(),
            completion_tokens: s.completion_tokens,
        };
        let (is_loop, _) = detect_loop_details(&completion_full_text(&comp));
        if s.passed {
            passed += 1;
        }
        if is_loop {
            loops += 1;
        }
        if s.finish_reason == "length" {
            max_tok += 1;
        }
        rew_sum += s.reward;

        println!(
            "  [{}] {:26} ({:12}) rew={:+.3} | tok={:4} | {:6.0}ms | fin={:10} | loop={} | {}",
            if s.passed { "PASS" } else { "FAIL" },
            g.task_id,
            g.verifier,
            s.reward,
            s.completion_tokens,
            s.elapsed_ms,
            s.finish_reason,
            if is_loop { 1 } else { 0 },
            s.reason
        );

        rows.push(json!({
            "task_id": g.task_id,
            "verifier": g.verifier,
            "passed": s.passed,
            "reward": s.reward,
            "reason": s.reason,
            "finish_reason": s.finish_reason,
            "completion_tokens": s.completion_tokens,
            "elapsed_ms": s.elapsed_ms,
            "is_loop": is_loop,
            "content": s.content,
            "reasoning_content": s.reasoning_content,
            "tool_calls": s.tool_calls,
        }));
    }

    let n = groups.len().max(1);
    let mean_rew = rew_sum / n as f64;
    println!(
        "--> {suite_name}: PASS {}/{} ({:.1}%) | mean_rew={:.4} | loops={} | max_tok={} | {:.1}s",
        passed,
        groups.len(),
        100.0 * passed as f64 / n as f64,
        mean_rew,
        loops,
        max_tok,
        elapsed
    );

    Ok(json!({
        "suite": suite_name,
        "tasks": groups.len(),
        "passed": passed,
        "pass_rate": ((passed as f64 / n as f64) * 10000.0).round() / 10000.0,
        "mean_reward": (mean_rew * 10000.0).round() / 10000.0,
        "loops": loops,
        "max_tok": max_tok,
        "elapsed_s": (elapsed * 10.0).round() / 10.0,
        "rows": rows,
    }))
}

pub fn run_eval(args: &EvalArgs) -> Result<(), Box<dyn std::error::Error>> {
    let main_name = args
        .tasks_jsonl
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("main");
    let main_res = eval_suite(main_name, &args.tasks_jsonl, args)?;

    let mut report = serde_json::Map::new();
    report.insert("base_url".into(), json!(args.base_url));
    report.insert("night1".into(), main_res);

    if let Some(ref gp) = args.gate_jsonl {
        if gp.exists() {
            let gate_res = eval_suite("eval_gate", gp, args)?;
            report.insert("eval_gate".into(), gate_res);
        }
    }

    if let Some(ref out) = args.out_json {
        if let Some(p) = out.parent() {
            fs::create_dir_all(p)?;
        }
        fs::write(out, serde_json::to_string_pretty(&Value::Object(report))?)?;
        println!("\nSaved -> {}", out.display());
    }
    Ok(())
}
