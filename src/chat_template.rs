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
