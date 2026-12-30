//! Recursive outbound JSON scrubber for Anthropic Messages and OpenAI
//! Chat Completions / Responses API payloads.
//!
//! Targets `system`, `instructions`, `input`, `messages[]`, `tools`, and
//! `metadata` while preserving protocol metadata keys and byte-for-byte signed
//! Claude `thinking` / `redacted_thinking` blocks.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::detect::Detector;
use crate::vault::Vault;

/// Summary of entities scrubbed from a single request (zero raw content).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScrubReport {
    pub counts: BTreeMap<&'static str, usize>,
    pub total_replacements: usize,
}

impl ScrubReport {
    fn record(&mut self, rule_id: &'static str) {
        *self.counts.entry(rule_id).or_insert(0) += 1;
        self.total_replacements += 1;
    }

    pub fn is_empty(&self) -> bool {
        self.total_replacements == 0
    }
}

/// Scans `text` and replaces detected secrets/PII with session surrogates,
/// skipping any exact values present in `allowlist`.
pub fn scrub_text_with_allowlist(
    text: &str,
    detector: &Detector,
    vault: &mut Vault,
    report: &mut ScrubReport,
    allowlist: &[String],
) -> String {
    let detections = detector.scan(text);
    if detections.is_empty() {
        return text.to_string();
    }

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;

    for d in detections {
        if d.start < cursor {
            continue;
        }
        out.push_str(&text[cursor..d.start]);
        let original = &text[d.start..d.end];
        if !allowlist.is_empty() && allowlist.iter().any(|a| a == original || original.contains(a.as_str()) && a.len() >= 4 && a == original.trim()) {
            out.push_str(original);
        } else if !allowlist.is_empty() && allowlist.iter().any(|a| !a.is_empty() && original.ends_with(a.as_str())) {
            out.push_str(original);
        } else {
            let surrogate = vault.tokenize(original);
            out.push_str(&surrogate);
            report.record(d.rule_id);
        }
        cursor = d.end;
    }

    out.push_str(&text[cursor..]);
    out
}

/// Scans `text` and replaces detected secrets/PII with session surrogates.
pub fn scrub_text(
    text: &str,
    detector: &Detector,
    vault: &mut Vault,
    report: &mut ScrubReport,
) -> String {
    scrub_text_with_allowlist(text, detector, vault, report, &[])
}

/// Scrubs sensitive values inside an Anthropic or OpenAI-compatible JSON request body.
pub fn scrub_json_payload(
    value: &mut Value,
    detector: &Detector,
    vault: &mut Vault,
) -> ScrubReport {
    scrub_json_payload_with_allowlist(value, detector, vault, &[])
}

/// Scrubs sensitive values inside a JSON request body while skipping allowlisted values.
pub fn scrub_json_payload_with_allowlist(
    value: &mut Value,
    detector: &Detector,
    vault: &mut Vault,
    allowlist: &[String],
) -> ScrubReport {
    let mut report = ScrubReport::default();

    if let Value::Object(map) = value {
        for key in [
            "system",
            "systemInstruction",
            "instructions",
            "input",
            "messages",
            "contents",
            "tools",
            "metadata",
        ] {
            if let Some(field) = map.get_mut(key) {
                let inside_tool = key == "metadata";
                scrub_value_recursive(
                    field,
                    detector,
                    vault,
                    &mut report,
                    true,
                    inside_tool,
                    allowlist,
                );
            }
        }
    }

    report
}

fn scrub_value_recursive(
    value: &mut Value,
    detector: &Detector,
    vault: &mut Vault,
    report: &mut ScrubReport,
    scrub_string: bool,
    inside_tool_payload: bool,
    allowlist: &[String],
) {
    match value {
        Value::String(s) => {
            if scrub_string {
                let scrubbed =
                    scrub_text_with_allowlist(s, detector, vault, report, allowlist);
                if scrubbed != *s {
                    *s = scrubbed;
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                scrub_value_recursive(
                    item,
                    detector,
                    vault,
                    report,
                    scrub_string,
                    inside_tool_payload,
                    allowlist,
                );
            }
        }
        Value::Object(map) => {
            // Preserve Claude signed `thinking` and `redacted_thinking` blocks byte-for-byte.
            if !inside_tool_payload {
                if let Some(block_type) = map.get("type").and_then(Value::as_str) {
                    if block_type == "thinking" || block_type == "redacted_thinking" {
                        return;
                    }
                }
            }

            let is_protocol_tool_obj = !inside_tool_payload
                && map
                    .get("type")
                    .and_then(Value::as_str)
                    .map(|t| matches!(t, "tool_use" | "function_call"))
                    .unwrap_or(false);

            for (k, v) in map.iter_mut() {
                if !inside_tool_payload && is_metadata_key(k) {
                    continue;
                }
                let child_inside_tool = inside_tool_payload
                    || (is_protocol_tool_obj && matches!(k.as_str(), "input" | "arguments"));
                let child_scrub = scrub_string || is_content_key(k) || child_inside_tool;
                scrub_value_recursive(
                    v,
                    detector,
                    vault,
                    report,
                    child_scrub,
                    child_inside_tool,
                    allowlist,
                );
            }
        }
        _ => {}
    }
}

fn is_metadata_key(key: &str) -> bool {
    matches!(
        key,
        "role"
            | "type"
            | "id"
            | "tool_use_id"
            | "tool_call_id"
            | "call_id"
            | "model"
            | "name"
            | "stop_reason"
            | "finish_reason"
            | "index"
            | "signature"
    )
}

fn is_content_key(key: &str) -> bool {
    matches!(
        key,
        "text" | "content" | "instructions" | "input" | "output" | "system" | "arguments" | "description"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrubs_anthropic_system_messages_and_tool_results() {
        let detector = Detector::new();
        let mut vault = Vault::with_seed(123);
        let mut payload: Value =
            serde_json::from_str(include_str!("../fixtures/anthropic_request.json")).unwrap();

        let report = scrub_json_payload(&mut payload, &detector, &mut vault);
        assert!(report.total_replacements >= 6);

        let serialized = serde_json::to_string(&payload).unwrap();
        assert!(!serialized.contains("123-45-6789"));
        assert!(!serialized.contains("MRN-00482917"));
        assert!(!serialized.contains("dr.elena.vance@example-health.test"));
        assert!(!serialized.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!serialized.contains("sk-ant-api03-SYNTHETIC"));
        assert!(serialized.contains("__PHI_"));

        assert_eq!(payload["model"], "claude-sonnet-4-20250514");
        assert_eq!(payload["messages"][1]["content"][0]["name"], "read_file");
    }

    #[test]
    fn preserves_signed_claude_thinking_blocks_byte_for_byte() {
        let detector = Detector::new();
        let mut vault = Vault::with_seed(321);
        let mut payload = serde_json::json!({
            "messages": [{
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "User mentioned 123-45-6789 and ops@example.test",
                        "signature": "sig_exact_abc123_DB_PASSWORD=keepme"
                    },
                    {
                        "type": "redacted_thinking",
                        "data": "opaque_signed_payload_123-45-6789"
                    },
                    {
                        "type": "text",
                        "text": "Visible reply with 123-45-6789"
                    }
                ]
            }]
        });

        let report = scrub_json_payload(&mut payload, &detector, &mut vault);
        assert_eq!(report.total_replacements, 1);

        let content = payload["messages"][0]["content"].as_array().unwrap();
        assert_eq!(
            content[0]["thinking"],
            "User mentioned 123-45-6789 and ops@example.test"
        );
        assert_eq!(content[0]["signature"], "sig_exact_abc123_DB_PASSWORD=keepme");
        assert_eq!(content[1]["data"], "opaque_signed_payload_123-45-6789");
        assert!(!content[2]["text"].as_str().unwrap().contains("123-45-6789"));
    }

    #[test]
    fn scrubs_tools_metadata_and_name_id_inside_tool_inputs() {
        let detector = Detector::new();
        let mut vault = Vault::with_seed(888);
        let mut payload = serde_json::json!({
            "tools": [{
                "name": "lookup_user",
                "description": "Connects with redis://:supersecret@cache.internal:6379"
            }],
            "metadata": {
                "user_email": "admin@example.test"
            },
            "messages": [{
                "role": "assistant",
                "content": [{
                    "type": "tool_use",
                    "id": "toolu_01",
                    "name": "create_account",
                    "input": {
                        "name": "ops@example.test",
                        "id": "123-45-6789"
                    }
                }]
            }]
        });

        let report = scrub_json_payload(&mut payload, &detector, &mut vault);
        assert!(report.total_replacements >= 4);

        let serialized = serde_json::to_string(&payload).unwrap();
        assert!(!serialized.contains("supersecret"));
        assert!(!serialized.contains("admin@example.test"));
        assert!(!serialized.contains("ops@example.test"));
        assert!(!serialized.contains("123-45-6789"));
        // Protocol-level tool name/id remain intact.
        assert_eq!(payload["tools"][0]["name"], "lookup_user");
        assert_eq!(payload["messages"][0]["content"][0]["id"], "toolu_01");
        assert_eq!(payload["messages"][0]["content"][0]["name"], "create_account");
    }

    #[test]
    fn scrubs_openai_responses_api_and_env_secrets() {
        let detector = Detector::new();
        let mut vault = Vault::with_seed(456);
        let mut payload = serde_json::json!({
            "model": "gpt-5-codex",
            "instructions": "Repo context for ops@example.test",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": "DB_PASSWORD=supersecretpassword\npostgres://app:hunter2@db.internal:5432/prod"
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_123",
                    "output": "token=xoxb-1234567890-1234567890-abcdefgh"
                }
            ]
        });

        let report = scrub_json_payload(&mut payload, &detector, &mut vault);
        assert!(report.total_replacements >= 4);
        let serialized = serde_json::to_string(&payload).unwrap();
        assert!(!serialized.contains("supersecretpassword"));
        assert!(!serialized.contains("hunter2"));
        assert!(!serialized.contains("xoxb-1234567890"));
        assert!(!serialized.contains("ops@example.test"));
        assert_eq!(payload["input"][1]["call_id"], "call_123");
    }
}
