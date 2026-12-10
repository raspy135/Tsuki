//! Byte-exact native Inkling-2-Mini chat template renderer (zero Python/Jinja2).
//!
//! Matches `models/Inkling-2-Mini-Unbound-noloop-v2-cand/chat_template.jinja` for standard
//! chat messages, tools, reasoning_content, content, and tool_calls.

use serde_json::{Map, Value};

fn canonical_json_compact_sorted(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()),
        Value::Array(arr) => {
            let parts: Vec<String> = arr.iter().map(canonical_json_compact_sorted).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .iter()
                .map(|k| {
                    format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap(),
                        canonical_json_compact_sorted(&map[*k])
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

fn emit_effort(out: &mut String, effort: f32) {
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    if effort == 0.0 {
        out.push('0');
    } else {
        out.push_str(&format!("{effort}"));
    }
    out.push_str("<|end_message|>");
}

/// Renders `(prompt_text, full_text)` for a prompt (`messages`, `tools`) plus one assistant completion
/// (`reasoning_content`, `content`, `tool_calls`), matching `chat_template.jinja` byte-for-byte.
pub fn render_prompt_and_full(
    messages: &[Value],
    tools: &[Value],
    reasoning_content: &str,
    content: &str,
    tool_calls: &[Value],
) -> (String, String) {
    let mut prompt = String::new();

    if !tools.is_empty() {
        let mut specs = Vec::with_capacity(tools.len());
        for t in tools {
            let fn_obj = t.get("function").unwrap_or(t);
            let mut m = Map::new();
            m.insert(
                "description".into(),
                Value::String(
                    fn_obj
                        .get("description")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string(),
                ),
            );
            m.insert(
                "name".into(),
                Value::String(
                    fn_obj
                        .get("name")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string(),
                ),
            );
            m.insert(
                "parameters".into(),
                fn_obj
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| Value::Object(Map::new())),
            );
            m.insert(
                "type".into(),
                Value::String(
                    t.get("type")
                        .and_then(|x| x.as_str())
                        .unwrap_or("function")
                        .to_string(),
                ),
            );
            specs.push(Value::Object(m));
        }
        prompt.push_str("<|message_system|>tool_declare<|content_xml|>");
        prompt.push_str(&canonical_json_compact_sorted(&Value::Array(specs)));
        prompt.push_str("<|end_message|>");
    }

    let mut effort_emitted = false;
    for msg in messages {
        let role = msg.get("role").and_then(|x| x.as_str()).unwrap_or("user");
        if !effort_emitted && role != "system" {
            emit_effort(&mut prompt, 0.9);
            effort_emitted = true;
        }
        let rtok = match role {
            "user" => "<|message_user|>",
            "assistant" => "<|message_model|>",
            "system" => "<|message_system|>",
            "tool" => "<|message_tool|>",
            _ => "<|message_user|>",
        };
        if let Some(rc) = msg.get("reasoning_content").and_then(|x| x.as_str()) {
            if role == "assistant" && !rc.is_empty() {
                prompt.push_str(rtok);
                prompt.push_str("<|content_thinking|>");
                prompt.push_str(rc);
                prompt.push_str("<|end_message|>");
            }
        }
        if let Some(txt) = msg.get("content").and_then(|x| x.as_str()) {
            if !txt.is_empty() || role != "assistant" {
                prompt.push_str(rtok);
                prompt.push_str("<|content_text|>");
                prompt.push_str(txt);
                prompt.push_str("<|end_message|>");
            }
        }
    }
    if !effort_emitted {
        emit_effort(&mut prompt, 0.9);
    }

    let mut full = prompt.clone();
    if !reasoning_content.is_empty() {
        full.push_str("<|message_model|><|content_thinking|>");
        full.push_str(reasoning_content);
        full.push_str("<|end_message|>");
    }
    if !content.is_empty() || (reasoning_content.is_empty() && tool_calls.is_empty()) {
        full.push_str("<|message_model|><|content_text|>");
        full.push_str(content);
        full.push_str("<|end_message|>");
    }
    for tc in tool_calls {
        let fn_obj = tc.get("function").unwrap_or(tc);
        let name = fn_obj.get("name").and_then(|x| x.as_str()).unwrap_or("");
        let args_val = match fn_obj.get("arguments") {
            Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::Object(Map::new())),
            Some(v @ Value::Object(_)) => v.clone(),
            _ => Value::Object(Map::new()),
        };
        full.push_str("<|message_model|>");
        full.push_str(name);
        full.push_str("<|content_invoke_tool_json|>{\"name\":");
        full.push_str(&serde_json::to_string(name).unwrap());
        full.push_str(",\"args\":");
        full.push_str(&canonical_json_compact_sorted(&args_val));
        full.push_str("}<|end_message|>");
    }
    full.push_str("<|content_model_end_sampling|>");

    (prompt, full)
}

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B exact ChatML + XML tool-call token encoder (matches smalltide-cli/src/qwen4_chat.rs)
// ---------------------------------------------------------------------------

pub const QWEN4_IM_START: u32 = 248045;
pub const QWEN4_IM_END: u32 = 248046;
pub const QWEN4_TOOL_CALL_START: u32 = 248058;
pub const QWEN4_TOOL_CALL_END: u32 = 248059;
pub const QWEN4_THINK_START: u32 = 248068;
pub const QWEN4_THINK_END: u32 = 248069;

fn qwen4_normalize_tool_spec(t: &Value) -> Option<Value> {
    let obj = t.as_object()?;
    if obj.get("type").and_then(|v| v.as_str()) == Some("function") && obj.contains_key("function") {
        Some(t.clone())
    } else if let Some(f) = obj.get("function") {
        Some(serde_json::json!({"type": "function", "function": f}))
    } else {
        Some(serde_json::json!({"type": "function", "function": t}))
    }
}

fn qwen4_param_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn qwen4_push_tools_block(tok: &smalltide_io::tokenizer::BpeTokenizer, ids: &mut Vec<u32>, tools: &[Value]) {
    let norm: Vec<Value> = tools.iter().filter_map(qwen4_normalize_tool_spec).collect();
    if norm.is_empty() {
        return;
    }
    ids.extend_from_slice(&tok.encode_ordinary(
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    ));
    for t in &norm {
        let js = serde_json::to_string(t).unwrap_or_default();
        ids.extend_from_slice(&tok.encode_ordinary(&js));
        ids.extend_from_slice(&tok.encode_ordinary("\n"));
    }
    ids.extend_from_slice(&tok.encode_ordinary(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    ));
    ids.push(QWEN4_TOOL_CALL_START);
    ids.extend_from_slice(&tok.encode_ordinary(
        "\n<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n",
    ));
    ids.push(QWEN4_TOOL_CALL_END);
}

fn qwen4_push_tool_call(tok: &smalltide_io::tokenizer::BpeTokenizer, ids: &mut Vec<u32>, tc: &Value) {
    let fn_obj = tc.get("function").unwrap_or(tc);
    let name = fn_obj.get("name").and_then(|x| x.as_str()).unwrap_or("");
    let args_val = match fn_obj.get("arguments") {
        Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::Object(Map::new())),
        Some(v) => v.clone(),
        None => Value::Object(Map::new()),
    };
    let mut body = String::with_capacity(64);
    body.push_str("<function=");
    body.push_str(name);
    body.push_str(">\n");
    if let Some(map) = args_val.as_object() {
        for (k, v) in map {
            body.push_str("<parameter=");
            body.push_str(k);
            body.push_str(">\n");
            body.push_str(&qwen4_param_text(v));
            body.push_str("\n</parameter>\n");
        }
    }
    body.push_str("</function>\n");
    ids.push(QWEN4_TOOL_CALL_START);
    ids.extend_from_slice(&tok.encode_ordinary("\n"));
    ids.extend_from_slice(&tok.encode_ordinary(&body));
    ids.push(QWEN4_TOOL_CALL_END);
}

fn msg_text(msg: &Value) -> String {
    match msg.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            for p in arr {
                if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

/// Encodes `(prompt_ids, full_ids)` for Qwen4-35B-A3B matching `smalltide-cli/src/qwen4_chat.rs` token-for-token!
pub fn encode_qwen4_prompt_and_full(
    tok: &smalltide_io::tokenizer::BpeTokenizer,
    messages: &[Value],
    tools: &[Value],
    reasoning_content: &str,
    content: &str,
    tool_calls: &[Value],
    effort: &str,
) -> (Vec<u32>, Vec<u32>) {
    let nl = tok.encode_ordinary("\n");
    let mut prompt: Vec<u32> = Vec::with_capacity(512);

    // 1. Leading system turn: `Reasoning effort is set to {effort}.` + optional `<tools>` block.
    prompt.push(QWEN4_IM_START);
    prompt.extend_from_slice(&tok.encode_ordinary(&format!("system\nReasoning effort is set to {effort}.")));
    if !tools.is_empty() {
        qwen4_push_tools_block(tok, &mut prompt, tools);
    }
    prompt.push(QWEN4_IM_END);
    prompt.extend_from_slice(&nl);

    // 2. Conversation turns
    for msg in messages {
        let role_lc = msg.get("role").and_then(|x| x.as_str()).unwrap_or("user").trim().to_ascii_lowercase();
        let role = match role_lc.as_str() {
            "developer" | "system" => "system",
            "user" | "human" => "user",
            "assistant" | "model" => "assistant",
            "tool" | "function" => "tool",
            other => other,
        };
        let txt = msg_text(msg);
        match role {
            "system" | "user" => {
                prompt.push(QWEN4_IM_START);
                prompt.extend_from_slice(&tok.encode_ordinary(&format!("{role}\n")));
                if !txt.is_empty() {
                    prompt.extend_from_slice(&tok.encode_ordinary(&txt));
                }
                prompt.push(QWEN4_IM_END);
                prompt.extend_from_slice(&nl);
            }
            "assistant" => {
                prompt.push(QWEN4_IM_START);
                prompt.extend_from_slice(&tok.encode_ordinary("assistant\n"));
                prompt.push(QWEN4_THINK_START);
                if let Some(rc) = msg.get("reasoning_content").and_then(|x| x.as_str()) {
                    let rt = rc.trim();
                    if !rt.is_empty() {
                        prompt.extend_from_slice(&tok.encode_ordinary(rt));
                    }
                }
                prompt.push(QWEN4_THINK_END);
                let trimmed = txt.trim();
                if !trimmed.is_empty() {
                    prompt.extend_from_slice(&tok.encode_ordinary(trimmed));
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(|x| x.as_array()) {
                    for tc in tcs {
                        qwen4_push_tool_call(tok, &mut prompt, tc);
                    }
                }
                prompt.push(QWEN4_IM_END);
                prompt.extend_from_slice(&nl);
            }
            "tool" => {
                prompt.push(QWEN4_IM_START);
                prompt.extend_from_slice(&tok.encode_ordinary("tool\n"));
                if !txt.is_empty() {
                    prompt.extend_from_slice(&tok.encode_ordinary(&txt));
                }
                prompt.extend_from_slice(&nl);
                prompt.push(QWEN4_IM_END);
                prompt.extend_from_slice(&nl);
            }
            other => {
                prompt.push(QWEN4_IM_START);
                prompt.extend_from_slice(&tok.encode_ordinary(&format!("{other}\n")));
                if !txt.is_empty() {
                    prompt.extend_from_slice(&tok.encode_ordinary(&txt));
                }
                prompt.push(QWEN4_IM_END);
                prompt.extend_from_slice(&nl);
            }
        }
    }

    // 3. Generation prompt: `<|im_start|>assistant\n<think>`
    prompt.push(QWEN4_IM_START);
    prompt.extend_from_slice(&tok.encode_ordinary("assistant\n"));
    prompt.push(QWEN4_THINK_START);
    if effort == "off" {
        prompt.push(QWEN4_THINK_END);
    }

    // 4. Assistant completion tokens
    let mut full = prompt.clone();
    if effort != "off" {
        let rt = reasoning_content.trim();
        if !rt.is_empty() {
            full.extend_from_slice(&tok.encode_ordinary(rt));
        }
        full.push(QWEN4_THINK_END);
    }
    let ct = content.trim();
    if !ct.is_empty() {
        full.extend_from_slice(&tok.encode_ordinary(ct));
    }
    for tc in tool_calls {
        qwen4_push_tool_call(tok, &mut full, tc);
    }
    full.push(QWEN4_IM_END);

    (prompt, full)
}
