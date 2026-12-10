//! Model-driven self-distillation (`self_distill.rs`):
//!
//! Uses the local model itself (via OpenAI-compatible `/v1/chat/completions`, e.g. SmallTide)
//! to reflect on real waking-log episodes (tool_recovery, tool_failure, tool_success,
//! loop_retry_abort) together with their actual next-turn execution outcomes, and distill:
//!
//!   1. Reusable Skill Library (`skills/distilled_skills.jsonl` + `skills/DISTILLED_SKILLS.md`)
//!      capturing what worked, what failed, and concrete trigger/do/avoid rules.
//!   2. Per-episode `hindsight_note` + `distilled_skill` fields attached directly to
//!      `tasks/distilled_waking.jsonl` so `tsuki dream --opsd` can run dense token-level
//!      Hindsight On-Policy Self-Distillation on the exact same Method-B 48L engine.

use crate::http_client::http_post_json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct SelfDistillConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub skills_dir: std::path::PathBuf,
    pub concurrency: usize,
    pub timeout_secs: u64,
    pub drop_low_value: bool,
}

impl Default for SelfDistillConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8001".into(),
            model: "inkling-2-mini".into(),
            api_key: None,
            skills_dir: std::path::PathBuf::from(r"C:\Users\raspb\git\tsuki\skills"),
            concurrency: 2,
            timeout_secs: 120,
            drop_low_value: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistilledSkill {
    pub skill_name: String,
    pub title: String,
    pub category: String, // "tool_recovery" | "tool_failure" | "tool_success" | "workflow"
    pub tools: Vec<String>,
    pub when_to_use: String,
    pub skill_rule: String,
    pub avoid: String,
    pub hindsight_note: String,
    pub success_count: usize,
    pub recovery_count: usize,
    pub failure_count: usize,
    pub source_episodes: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ModelDistillJson {
    #[serde(default = "default_true")]
    worth_keeping: bool,
    #[serde(default)]
    skill_name: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    category: String,
    #[serde(default)]
    when_to_use: String,
    #[serde(default)]
    skill_rule: String,
    #[serde(default)]
    avoid: String,
    #[serde(default)]
    hindsight_note: String,
}

fn default_true() -> bool {
    true
}

fn take_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...[truncated]");
            break;
        }
        out.push(ch);
    }
    out
}

fn normalize_slug(raw: &str, fallback: &str) -> String {
    let mut out = String::new();
    let mut prev_us = false;
    for ch in raw.trim().chars() {
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_alphanumeric() {
            out.push(c);
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
        if out.len() >= 48 {
            break;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.len() >= 3 {
        trimmed
    } else {
        fallback.to_string()
    }
}

/// Extracts the first balanced JSON object `{...}` from a model reply (handles markdown fences and `<think>`).
fn extract_json_object(raw: &str) -> Option<String> {
    let stripped = if let Some(idx) = raw.rfind("</think>") {
        &raw[idx + "</think>".len()..]
    } else {
        raw
    };

    let bytes = stripped.as_bytes();
    let mut start = None;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;

    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            b'}' => {
                if depth > 0 {
                    depth -= 1;
                    if depth == 0 {
                        if let Some(s) = start {
                            return Some(stripped[s..=i].to_string());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn build_episode_summary(ep: &Value) -> String {
    let kind = ep
        .get("episode_kind")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    let mut s = format!("EPISODE_KIND: {kind}\n");

    // Available tool names
    if let Some(tools) = ep.get("tools").and_then(|v| v.as_array()) {
        let names: Vec<&str> = tools
            .iter()
            .filter_map(|t| {
                let f = t.get("function").filter(|v| v.is_object()).unwrap_or(t);
                f.get("name").and_then(|v| v.as_str())
            })
            .collect();
        if !names.is_empty() {
            s.push_str(&format!("AVAILABLE_TOOLS: {}\n", names.join(", ")));
        }
    }

    // Recent user + assistant/tool turns from trimmed messages (last 4 non-system messages)
    if let Some(msgs) = ep.get("messages").and_then(|v| v.as_array()) {
        let recent: Vec<&Value> = msgs
            .iter()
            .filter(|m| m.get("role").and_then(|v| v.as_str()) != Some("system"))
            .collect();
        let start = recent.len().saturating_sub(4);
        s.push_str("\nCONTEXT_BEFORE_ACTION:\n");
        for m in &recent[start..] {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("?");
            let content = m
                .get("content")
                .map(|v| match v {
                    Value::String(st) => st.clone(),
                    other => other.to_string(),
                })
                .unwrap_or_default();
            if !content.trim().is_empty() {
                s.push_str(&format!("  [{role}]: {}\n", take_chars(content.trim(), 450)));
            }
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs.iter().take(2) {
                    let f = tc.get("function").unwrap_or(tc);
                    let n = f.get("name").and_then(|v| v.as_str()).unwrap_or("?");
                    let a = f.get("arguments").and_then(|v| v.as_str()).unwrap_or("");
                    s.push_str(&format!(
                        "  [{role} tool_call]: {n}({})\n",
                        take_chars(a, 240)
                    ));
                }
            }
        }
    }

    if let Some(prior_err) = ep.get("prior_error_snippet").and_then(|v| v.as_str()) {
        if !prior_err.trim().is_empty() {
            s.push_str(&format!(
                "\nPRIOR_ERROR_SEEN_IN_PROMPT:\n  {}\n",
                take_chars(prior_err.trim(), 450)
            ));
        }
    }
    if let Some(pm) = ep.get("prior_assistant_mistake").and_then(|v| v.as_str()) {
        if !pm.trim().is_empty() {
            s.push_str(&format!(
                "\nPRIOR_MODEL_MISTAKE_BEFORE_USER_CORRECTION:\n  {}\n",
                take_chars(pm.trim(), 450)
            ));
        }
    }
    if let Some(uc) = ep.get("user_correction_text").and_then(|v| v.as_str()) {
        if !uc.trim().is_empty() {
            s.push_str(&format!(
                "\nUSER_CORRECTION:\n  {}\n",
                take_chars(uc.trim(), 450)
            ));
        }
    }

    // Model's actual action in this turn
    if let Some(resp) = ep.get("observed_response").and_then(|v| v.as_object()) {
        s.push_str("\nMODEL_ACTION_TAKEN:\n");
        if let Some(tcs) = resp.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs.iter().take(3) {
                let f = tc.get("function").unwrap_or(tc);
                let n = f.get("name").and_then(|v| v.as_str()).unwrap_or("?");
                let a = f
                    .get("arguments")
                    .map(|v| match v {
                        Value::String(st) => st.clone(),
                        other => other.to_string(),
                    })
                    .unwrap_or_default();
                s.push_str(&format!("  tool_call: {n}({})\n", take_chars(&a, 380)));
            }
        }
        if let Some(c) = resp.get("content").and_then(|v| v.as_str()) {
            if !c.trim().is_empty() {
                s.push_str(&format!("  text: {}\n", take_chars(c.trim(), 380)));
            }
        }
    }

    // Actual execution outcomes from the following turn
    if let Some(outs) = ep.get("observed_tool_outcomes").and_then(|v| v.as_array()) {
        if !outs.is_empty() {
            s.push_str("\nACTUAL_EXECUTION_OUTCOME:\n");
            for o in outs.iter().take(3) {
                let n = o.get("tool_name").and_then(|v| v.as_str()).unwrap_or("?");
                let err = o.get("is_error").and_then(|v| v.as_bool()).unwrap_or(false);
                let snip = o.get("snippet").and_then(|v| v.as_str()).unwrap_or("");
                let status = if err { "ERROR" } else { "OK" };
                s.push_str(&format!(
                    "  [{status}] {n}: {}\n",
                    take_chars(snip.trim(), 450)
                ));
            }
        }
    }

    s
}

fn call_model_distill(
    cfg: &SelfDistillConfig,
    ep: &Value,
) -> Result<ModelDistillJson, String> {
    let summary = build_episode_summary(ep);
    let system_prompt = "\
You are a self-distillation analyst preparing reusable procedural agent skills and concise domain teacher rules \
from real waking logs BEFORE overnight dreaming (weight update).
Analyze the episode (user_correction, tool_recovery, tool_failure, tool_success, or loop_retry_abort) and output ONLY a single valid JSON object with these exact keys:
{
  \"worth_keeping\": true or false (MUST be false if trivial, empty, or purely private/personal facts with no reusable procedural lesson),
  \"skill_name\": \"short_snake_case_identifier (e.g. run_python_check_encoding, edit_file_exact_match)\",
  \"title\": \"Short human-readable skill title\",
  \"category\": \"user_correction\" or \"tool_recovery\" or \"tool_failure\" or \"tool_success\",
  \"when_to_use\": \"1 concise sentence describing when this procedural skill applies\",
  \"skill_rule\": \"Concrete actionable procedural rule: exact tool choice, parameter pattern, or verification step that works cleanly on the first try\",
  \"avoid\": \"Concrete mistake/anti-pattern to avoid (empty string if pure clean success)\",
  \"hindsight_note\": \"1-2 concise sentences of generalizable domain guidance for this exact situation (no meta-talk like 'previous attempt')\"
}
PRIVACY & SEPARATION RULE (STRICT):
- NEVER include personal names, email addresses, account/contact details, private schedules, project-specific secrets, or local user paths.
- Abstract any specific paths/IDs/domains into placeholders like <path>, <id>, <domain>.
- Distill ONLY generalizable procedural/tool-use skills (personal preferences/facts belong in external memory, NOT in skills or model weights).
Output ONLY JSON.";

    let body = json!({
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": summary}
        ],
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 16384,
        "reasoning_effort": "medium",
        "chat_template_kwargs": {"enable_thinking": true},
        "stream": false
    });

    let url = format!("{}/v1/chat/completions", cfg.base_url.trim_end_matches('/'));
    let payload = serde_json::to_vec(&body).map_err(|e| e.to_string())?;
    let resp = http_post_json(&url, &payload, cfg.api_key.as_deref(), cfg.timeout_secs)?;
    if resp.status < 200 || resp.status >= 300 {
        return Err(format!(
            "HTTP {}: {}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        ));
    }

    let v: Value = serde_json::from_slice(&resp.body).map_err(|e| format!("parse resp: {e}"))?;
    let content = v
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())
        .unwrap_or("");
    let json_str = extract_json_object(content)
        .ok_or_else(|| format!("no JSON object found in model reply: {}", take_chars(content, 200)))?;
    let parsed: ModelDistillJson =
        serde_json::from_str(&json_str).map_err(|e| format!("invalid distill JSON: {e} | raw={}", take_chars(&json_str, 200)))?;
    Ok(parsed)
}

fn load_existing_skills(path: &Path) -> BTreeMap<String, DistilledSkill> {
    let mut map = BTreeMap::new();
    let Ok(f) = File::open(path) else {
        return map;
    };
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(sk) = serde_json::from_str::<DistilledSkill>(t) {
            map.insert(sk.skill_name.clone(), sk);
        }
    }
    map
}

fn write_skill_library(
    skills_dir: &Path,
    skills: &BTreeMap<String, DistilledSkill>,
) -> Result<(std::path::PathBuf, std::path::PathBuf), Box<dyn std::error::Error>> {
    fs::create_dir_all(skills_dir)?;
    let jsonl_path = skills_dir.join("distilled_skills.jsonl");
    let md_path = skills_dir.join("DISTILLED_SKILLS.md");

    {
        let mut w = BufWriter::new(File::create(&jsonl_path)?);
        for sk in skills.values() {
            writeln!(w, "{}", serde_json::to_string(sk)?)?;
        }
        w.flush()?;
    }

    {
        let mut w = BufWriter::new(File::create(&md_path)?);
        writeln!(w, "# Tsuki Distilled Agent Skills")?;
        writeln!(w)?;
        writeln!(
            w,
            "> Automatically self-distilled by the local model from real waking tool-use successes, recoveries, and failures."
        )?;
        writeln!(w)?;

        let sections = [
            ("user_correction", "## User-Corrected Skills (ユーザー指摘から学んだスキル)"),
            ("tool_recovery", "## Tool Recovery Skills (失敗からの修正パターン)"),
            ("tool_success", "## Verified Successful Workflows (うまくいった成功パターン)"),
            ("tool_failure", "## Failure Avoidance Rules (失敗回避ルール)"),
        ];

        let mut emitted: HashSet<String> = HashSet::new();
        for (cat, heading) in sections {
            let mut items: Vec<&DistilledSkill> = skills
                .values()
                .filter(|s| s.category == cat)
                .collect();
            items.sort_by(|a, b| {
                let ca = a.success_count + a.recovery_count + a.failure_count;
                let cb = b.success_count + b.recovery_count + b.failure_count;
                cb.cmp(&ca).then_with(|| a.skill_name.cmp(&b.skill_name))
            });
            if items.is_empty() {
                continue;
            }
            writeln!(w, "{heading}")?;
            writeln!(w)?;
            for sk in items {
                emitted.insert(sk.skill_name.clone());
                let tools_str = if sk.tools.is_empty() {
                    "-".to_string()
                } else {
                    sk.tools.join(", ")
                };
                writeln!(
                    w,
                    "### `{}` — {} (ok:{} / rec:{} / fail:{})",
                    sk.skill_name,
                    sk.title,
                    sk.success_count,
                    sk.recovery_count,
                    sk.failure_count
                )?;
                writeln!(w, "- **Tools**: `{tools_str}`")?;
                if !sk.when_to_use.is_empty() {
                    writeln!(w, "- **When**: {}", sk.when_to_use)?;
                }
                if !sk.skill_rule.is_empty() {
                    writeln!(w, "- **Do**: {}", sk.skill_rule)?;
                }
                if !sk.avoid.is_empty() {
                    writeln!(w, "- **Avoid**: {}", sk.avoid)?;
                }
                writeln!(w)?;
            }
        }

        // Any remaining custom category
        let rest: Vec<&DistilledSkill> = skills
            .values()
            .filter(|s| !emitted.contains(&s.skill_name))
            .collect();
        if !rest.is_empty() {
            writeln!(w, "## Other Distilled Skills")?;
            writeln!(w)?;
            for sk in rest {
                writeln!(w, "### `{}` — {}", sk.skill_name, sk.title)?;
                if !sk.when_to_use.is_empty() {
                    writeln!(w, "- **When**: {}", sk.when_to_use)?;
                }
                if !sk.skill_rule.is_empty() {
                    writeln!(w, "- **Do**: {}", sk.skill_rule)?;
                }
                if !sk.avoid.is_empty() {
                    writeln!(w, "- **Avoid**: {}", sk.avoid)?;
                }
                writeln!(w)?;
            }
        }
        w.flush()?;
    }

    Ok((jsonl_path, md_path))
}

#[derive(Debug, Default)]
pub struct SelfDistillStats {
    pub attempted: usize,
    pub succeeded: usize,
    pub kept: usize,
    pub dropped: usize,
    pub parse_errors: usize,
    pub total_skills: usize,
    pub new_skills: usize,
}

/// Runs the local model over extracted waking episodes to distill:
///   - `distilled_skill` and `hindsight_note` onto each episode
///   - deduplicated persistent skill library under `cfg.skills_dir`
pub fn run_self_distill(
    episodes: Vec<Value>,
    cfg: &SelfDistillConfig,
) -> Result<(Vec<Value>, SelfDistillStats), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let n = episodes.len();
    if n == 0 {
        return Ok((episodes, SelfDistillStats::default()));
    }

    println!(
        "[tsuki-self-distill] Distilling {} waking episodes via {} ({}, conc={})...",
        n, cfg.base_url, cfg.model, cfg.concurrency
    );

    let results: Arc<Mutex<Vec<Option<Result<ModelDistillJson, String>>>>> =
        Arc::new(Mutex::new((0..n).map(|_| None).collect()));
    let next_idx = Arc::new(Mutex::new(0usize));
    let ep_arc = Arc::new(episodes);
    let cfg_arc = Arc::new(cfg.clone());

    let workers = cfg.concurrency.max(1).min(n);
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let ep_c = Arc::clone(&ep_arc);
        let cfg_c = Arc::clone(&cfg_arc);
        let res_c = Arc::clone(&results);
        let idx_c = Arc::clone(&next_idx);
        handles.push(thread::spawn(move || loop {
            let idx = {
                let mut g = idx_c.lock().unwrap();
                if *g >= ep_c.len() {
                    break;
                }
                let cur = *g;
                *g += 1;
                cur
            };
            let r = call_model_distill(&cfg_c, &ep_c[idx]);
            let mut rg = res_c.lock().unwrap();
            rg[idx] = Some(r);
        }));
    }
    for h in handles {
        let _ = h.join();
    }

    let episodes = Arc::try_unwrap(ep_arc).unwrap_or_else(|a| (*a).clone());
    let results = Arc::try_unwrap(results).unwrap().into_inner().unwrap();

    let jsonl_path = cfg.skills_dir.join("distilled_skills.jsonl");
    let mut skill_map = load_existing_skills(&jsonl_path);
    let skills_before = skill_map.len();

    let mut stats = SelfDistillStats {
        attempted: n,
        ..Default::default()
    };
    let mut enriched = Vec::with_capacity(n);

    for (mut ep, res_opt) in episodes.into_iter().zip(results.into_iter()) {
        let ep_id = ep
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("dream_ep")
            .to_string();
        let ep_kind = ep
            .get("episode_kind")
            .and_then(|v| v.as_str())
            .unwrap_or("tool_failure")
            .to_string();
        let ep_tools: Vec<String> = ep
            .get("observed_tools")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        match res_opt {
            Some(Ok(dj)) => {
                stats.succeeded += 1;
                if !dj.worth_keeping && cfg.drop_low_value {
                    stats.dropped += 1;
                    continue;
                }
                let fallback_slug = format!("{}_{}", ep_kind, &ep_id[ep_id.len().saturating_sub(6)..]);
                let slug = normalize_slug(&dj.skill_name, &fallback_slug);
                let cat = match dj.category.trim() {
                    "user_correction" | "tool_recovery" | "tool_failure" | "tool_success" => dj.category.trim().to_string(),
                    _ => match ep_kind.as_str() {
                        "user_correction" | "tool_recovery" | "tool_failure" | "tool_success" => ep_kind.clone(),
                        _ => "tool_failure".to_string(),
                    },
                };
                let title = if dj.title.trim().is_empty() {
                    slug.replace('_', " ")
                } else {
                    dj.title.trim().to_string()
                };
                let hindsight = if dj.hindsight_note.trim().is_empty() {
                    dj.skill_rule.trim().to_string()
                } else {
                    dj.hindsight_note.trim().to_string()
                };

                // Attach distilled skill & hindsight directly onto the Dream task!
                if let Some(obj) = ep.as_object_mut() {
                    obj.insert("hindsight_note".into(), json!(hindsight));
                    obj.insert(
                        "distilled_skill".into(),
                        json!({
                            "skill_name": slug,
                            "title": title,
                            "category": cat,
                            "when_to_use": dj.when_to_use.trim(),
                            "skill_rule": dj.skill_rule.trim(),
                            "avoid": dj.avoid.trim(),
                        }),
                    );
                }

                // Merge into persistent skill library
                let entry = skill_map.entry(slug.clone()).or_insert_with(|| DistilledSkill {
                    skill_name: slug.clone(),
                    title: title.clone(),
                    category: cat.clone(),
                    tools: Vec::new(),
                    when_to_use: dj.when_to_use.trim().to_string(),
                    skill_rule: dj.skill_rule.trim().to_string(),
                    avoid: dj.avoid.trim().to_string(),
                    hindsight_note: hindsight.clone(),
                    success_count: 0,
                    recovery_count: 0,
                    failure_count: 0,
                    source_episodes: Vec::new(),
                });
                match ep_kind.as_str() {
                    "tool_success" => entry.success_count += 1,
                    "tool_recovery" | "user_correction" => entry.recovery_count += 1,
                    _ => entry.failure_count += 1,
                }
                for t in &ep_tools {
                    if !entry.tools.contains(t) {
                        entry.tools.push(t.clone());
                    }
                }
                if !entry.source_episodes.contains(&ep_id) {
                    entry.source_episodes.push(ep_id);
                }
                if !dj.avoid.trim().is_empty() && entry.avoid.is_empty() {
                    entry.avoid = dj.avoid.trim().to_string();
                }
                if dj.skill_rule.trim().len() > entry.skill_rule.len() {
                    entry.skill_rule = dj.skill_rule.trim().to_string();
                }

                stats.kept += 1;
                enriched.push(ep);
            }
            Some(Err(err)) => {
                stats.parse_errors += 1;
                eprintln!("[tsuki-self-distill] warn ({ep_id}): {err}");
                // Keep raw episode even if model call failed so nothing is silently lost
                stats.kept += 1;
                enriched.push(ep);
            }
            None => {
                stats.kept += 1;
                enriched.push(ep);
            }
        }
    }

    let (sk_jsonl, sk_md) = write_skill_library(&cfg.skills_dir, &skill_map)?;
    stats.total_skills = skill_map.len();
    stats.new_skills = skill_map.len().saturating_sub(skills_before);

    println!(
        "[tsuki-self-distill] Done in {:.2}s | ok={}/{} | kept={} dropped={} err={} | skills={} (+{} new)",
        t0.elapsed().as_secs_f64(),
        stats.succeeded,
        stats.attempted,
        stats.kept,
        stats.dropped,
        stats.parse_errors,
        stats.total_skills,
        stats.new_skills
    );
    println!(
        "[tsuki-self-distill] Skill library -> {} & {}",
        sk_jsonl.display(),
        sk_md.display()
    );

    let qd_path = write_quick_dream_prompt(&cfg.skills_dir, &skill_map)?;
    println!("[tsuki-self-distill] Quick Dream prompt -> {}", qd_path.display());

    Ok((enriched, stats))
}

/// Writes a compact (`<= 2200` chars) Quick Dream prompt sheet (`skills/QUICK_DREAM_PROMPT.md`)
/// that an agent or waking proxy can inject immediately while Deep Dream bakes the skills into weights.
pub fn write_quick_dream_prompt(
    skills_dir: &Path,
    skills: &BTreeMap<String, DistilledSkill>,
) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    fs::create_dir_all(skills_dir)?;
    let qd_path = skills_dir.join("QUICK_DREAM_PROMPT.md");
    let mut items: Vec<&DistilledSkill> = skills.values().collect();
    // Rank by evidence count (user_correction & recoveries prioritized, then successes, then failures)
    items.sort_by(|a, b| {
        let ca = if a.category == "user_correction" { 3 } else { 0 };
        let cb = if b.category == "user_correction" { 3 } else { 0 };
        let sa = ca + a.recovery_count * 2 + a.success_count + a.failure_count;
        let sb = cb + b.recovery_count * 2 + b.success_count + b.failure_count;
        sb.cmp(&sa).then_with(|| a.skill_name.cmp(&b.skill_name))
    });

    let mut out = String::from("## Learned Local Environment Skills (Tsuki Quick Dream)\n");
    const MAX_CHARS: usize = 2200;
    for sk in items {
        let tools_tag = if sk.tools.is_empty() {
            String::new()
        } else {
            format!("[{}] ", sk.tools.join(","))
        };
        let rule = take_chars(sk.skill_rule.trim(), 180);
        let avoid_part = if sk.avoid.trim().is_empty() {
            String::new()
        } else {
            format!(" Avoid: {}", take_chars(sk.avoid.trim(), 100))
        };
        let line = format!("- {tools_tag}**{}**: {rule}{avoid_part}\n", sk.skill_name);
        if out.chars().count() + line.chars().count() > MAX_CHARS {
            break;
        }
        out.push_str(&line);
    }
    fs::write(&qd_path, out)?;
    Ok(qd_path)
}

#[derive(Debug, Deserialize)]
struct ConsolidatedSkillItem {
    #[serde(default)]
    skill_name: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    category: String,
    #[serde(default)]
    merged_from: Vec<String>,
    #[serde(default)]
    when_to_use: String,
    #[serde(default)]
    skill_rule: String,
    #[serde(default)]
    avoid: String,
}

#[derive(Debug, Deserialize)]
struct ConsolidateResp {
    #[serde(default)]
    skills: Vec<ConsolidatedSkillItem>,
}

/// Merges near-duplicate skills in `skills/distilled_skills.jsonl` using the local model itself,
/// updates `DISTILLED_SKILLS.md`, and refreshes `QUICK_DREAM_PROMPT.md`.
pub fn run_consolidate_skills(
    cfg: &SelfDistillConfig,
    max_skills: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let jsonl_path = cfg.skills_dir.join("distilled_skills.jsonl");
    let existing = load_existing_skills(&jsonl_path);
    if existing.len() <= 1 {
        println!(
            "[tsuki-skills] Only {} skill(s) in {}; nothing to consolidate.",
            existing.len(),
            jsonl_path.display()
        );
        if !existing.is_empty() {
            let _ = write_quick_dream_prompt(&cfg.skills_dir, &existing);
        }
        return Ok(existing.len());
    }

    let mut catalog = String::new();
    for sk in existing.values() {
        catalog.push_str(&format!(
            "- slug: {} | cat: {} | tools: [{}] | ok:{} rec:{} fail:{}\n  when: {}\n  do: {}\n  avoid: {}\n",
            sk.skill_name,
            sk.category,
            sk.tools.join(","),
            sk.success_count,
            sk.recovery_count,
            sk.failure_count,
            take_chars(&sk.when_to_use, 140),
            take_chars(&sk.skill_rule, 200),
            take_chars(&sk.avoid, 140),
        ));
    }

    let sys = format!(
        "You are consolidating a local agent's distilled procedural skill library. Merge near-duplicate skills \
         (e.g. multiple skills about the same tool/pattern) into crisp canonical skills, strip ANY personal info \
         (names, emails, private facts, local user paths), keep at most {max_skills} highest-value non-overlapping \
         procedural skills, and output ONLY a single valid JSON object:\n\
         {{\"skills\": [{{\"skill_name\": \"snake_case\", \"title\": \"Short Title\", \
         \"category\": \"user_correction|tool_recovery|tool_success|tool_failure\", \"merged_from\": [\"old_slug_1\", \"old_slug_2\"], \
         \"when_to_use\": \"...\", \"skill_rule\": \"...\", \"avoid\": \"...\"}}]}}\n\
         Every `merged_from` MUST list exact original slugs from the input. Output ONLY JSON."
    );

    let body = json!({
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": catalog}
        ],
        "temperature": 0.1,
        "top_p": 0.9,
        "max_tokens": 16384,
        "reasoning_effort": "medium",
        "chat_template_kwargs": {"enable_thinking": true},
        "stream": false
    });
    let url = format!("{}/v1/chat/completions", cfg.base_url.trim_end_matches('/'));
    let payload = serde_json::to_vec(&body)?;
    println!(
        "[tsuki-skills] Consolidating {} skills -> max {} via {}...",
        existing.len(),
        max_skills,
        cfg.base_url
    );
    let resp = http_post_json(&url, &payload, cfg.api_key.as_deref(), cfg.timeout_secs.max(180))?;
    if resp.status < 200 || resp.status >= 300 {
        return Err(format!("HTTP {}: {}", resp.status, String::from_utf8_lossy(&resp.body)).into());
    }
    let v: Value = serde_json::from_slice(&resp.body)?;
    let content = v
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())
        .unwrap_or("");
    let json_str = extract_json_object(content)
        .ok_or_else(|| format!("no JSON object in consolidate reply: {}", take_chars(content, 240)))?;
    let parsed: ConsolidateResp = serde_json::from_str(&json_str)?;
    if parsed.skills.is_empty() {
        return Err("Consolidator returned 0 skills; keeping existing library unchanged.".into());
    }

    let mut merged_map: BTreeMap<String, DistilledSkill> = BTreeMap::new();
    for (i, item) in parsed.skills.into_iter().take(max_skills).enumerate() {
        let slug = normalize_slug(&item.skill_name, &format!("skill_{i}"));
        let mut ok_c = 0usize;
        let mut rec_c = 0usize;
        let mut fail_c = 0usize;
        let mut tools: Vec<String> = Vec::new();
        let mut eps: Vec<String> = Vec::new();
        let mut hindsight = String::new();
        for old_slug in &item.merged_from {
            if let Some(old) = existing.get(old_slug) {
                ok_c += old.success_count;
                rec_c += old.recovery_count;
                fail_c += old.failure_count;
                for t in &old.tools {
                    if !tools.contains(t) {
                        tools.push(t.clone());
                    }
                }
                for e in &old.source_episodes {
                    if !eps.contains(e) {
                        eps.push(e.clone());
                    }
                }
                if hindsight.is_empty() {
                    hindsight = old.hindsight_note.clone();
                }
            }
        }
        if ok_c + rec_c + fail_c == 0 {
            ok_c = 1;
        }
        let cat = match item.category.trim() {
            "user_correction" | "tool_recovery" | "tool_success" | "tool_failure" => item.category.trim().to_string(),
            _ => if rec_c > 0 { "tool_recovery".into() } else if ok_c > 0 { "tool_success".into() } else { "tool_failure".into() },
        };
        merged_map.insert(
            slug.clone(),
            DistilledSkill {
                skill_name: slug.clone(),
                title: if item.title.trim().is_empty() { slug.replace('_', " ") } else { item.title.trim().to_string() },
                category: cat,
                tools,
                when_to_use: item.when_to_use.trim().to_string(),
                skill_rule: item.skill_rule.trim().to_string(),
                avoid: item.avoid.trim().to_string(),
                hindsight_note: if hindsight.is_empty() { item.skill_rule.trim().to_string() } else { hindsight },
                success_count: ok_c,
                recovery_count: rec_c,
                failure_count: fail_c,
                source_episodes: eps,
            },
        );
    }

    let (sk_jsonl, sk_md) = write_skill_library(&cfg.skills_dir, &merged_map)?;
    let qd_md = write_quick_dream_prompt(&cfg.skills_dir, &merged_map)?;
    println!(
        "[tsuki-skills] Consolidated {} -> {} canonical skills in {:.2}s",
        existing.len(),
        merged_map.len(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "[tsuki-skills] Updated -> {}, {}, {}",
        sk_jsonl.display(),
        sk_md.display(),
        qd_md.display()
    );
    Ok(merged_map.len())
}

/// Appends verified `tool_recovery` & `tool_success` OPSD episodes into a bounded rolling
/// experience-replay JSONL (`max_replay` newest unique episodes) to prevent multi-night forgetting.
pub fn update_replay_pool(
    distilled_jsonl: &Path,
    replay_jsonl: &Path,
    max_replay: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    let mut by_id: Vec<(String, Value)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    // Newest episodes first from tonight's distilled file
    if let Ok(f) = File::open(distilled_jsonl) {
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let Ok(ep) = serde_json::from_str::<Value>(&line) else { continue };
            let kind = ep.get("episode_kind").and_then(|v| v.as_str()).unwrap_or("");
            let has_hs = !ep.get("hindsight_note").and_then(|v| v.as_str()).unwrap_or("").trim().is_empty();
            if has_hs && (kind == "user_correction" || kind == "tool_recovery" || kind == "tool_success") {
                let id = ep.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if !id.is_empty() && seen.insert(id.clone()) {
                    by_id.push((id, ep));
                }
            }
        }
    }
    // Fill remaining slots with prior replay episodes
    if let Ok(f) = File::open(replay_jsonl) {
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if by_id.len() >= max_replay {
                break;
            }
            let Ok(ep) = serde_json::from_str::<Value>(&line) else { continue };
            let id = ep.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
            if !id.is_empty() && seen.insert(id.clone()) {
                by_id.push((id, ep));
            }
        }
    }
    by_id.truncate(max_replay);

    if let Some(parent) = replay_jsonl.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut w = BufWriter::new(File::create(replay_jsonl)?);
    for (_, ep) in &by_id {
        writeln!(w, "{}", serde_json::to_string(ep)?)?;
    }
    w.flush()?;
    Ok(by_id.len())
}

pub fn print_skills_status(skills_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let jsonl_path = skills_dir.join("distilled_skills.jsonl");
    let map = load_existing_skills(&jsonl_path);
    println!("=== tsuki skills ({} canonical skills in {}) ===", map.len(), skills_dir.display());
    for sk in map.values() {
        println!(
            "  {:40} | {:13} | ok:{} rec:{} fail:{} | tools=[{}]",
            sk.skill_name,
            sk.category,
            sk.success_count,
            sk.recovery_count,
            sk.failure_count,
            sk.tools.join(",")
        );
    }
    let qd_path = skills_dir.join("QUICK_DREAM_PROMPT.md");
    if qd_path.exists() {
        println!("\nQuick Dream sheet: {}", qd_path.display());
    }
    Ok(())
}
