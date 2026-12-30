//! Recursive outbound JSON scrubber for Anthropic and OpenAI-compatible payloads.
//!
//! Targets `system`, `instructions`, `input`, `messages[]`, and tool outputs
//! while leaving protocol metadata keys (`role`, `type`, `id`, `model`, etc.)
//! intact.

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

/// Scans `text` and replaces detected PHI/PII/secrets with session surrogates.
pub fn scrub_text(
    text: &str,
    detector: &Detector,
    vault: &mut Vault,
    report: &mut ScrubReport,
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
        let surrogate = vault.tokenize(original);
        out.push_str(&surrogate);
        report.record(d.rule_id);
        cursor = d.end;
    }

    out.push_str(&text[cursor..]);
    out
}

/// Scrubs sensitive values inside an Anthropic or OpenAI-compatible JSON request body.
pub fn scrub_json_payload(
    value: &mut Value,
    detector: &Detector,
    vault: &mut Vault,
) -> ScrubReport {
    let mut report = ScrubReport::default();

    if let Value::Object(map) = value {
        for key in ["system", "instructions", "input", "messages"] {
            if let Some(field) = map.get_mut(key) {
                scrub_value_recursive(field, detector, vault, &mut report, true);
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
) {
    match value {
        Value::String(s) => {
            if scrub_string {
                let scrubbed = scrub_text(s, detector, vault, report);
                if scrubbed != *s {
                    *s = scrubbed;
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                scrub_value_recursive(item, detector, vault, report, scrub_string);
            }
        }
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if is_metadata_key(k) {
                    continue;
                }
                let child_scrub = scrub_string || is_content_key(k);
                scrub_value_recursive(v, detector, vault, report, child_scrub);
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
            | "model"
            | "name"
            | "stop_reason"
            | "finish_reason"
            | "index"
    )
}

fn is_content_key(key: &str) -> bool {
    matches!(
        key,
        "text" | "content" | "instructions" | "input" | "system" | "arguments"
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

        // Verify metadata keys remained intact.
        assert_eq!(payload["model"], "claude-sonnet-4-20250514");
        assert_eq!(payload["messages"][1]["content"][0]["name"], "read_file");

        // Verify referential integrity: MRN appears in system and tool_result -> same surrogate.
        let mrn_surrogate = vault.tokenize("MRN-00482917");
        let system_text = payload["system"][0]["text"].as_str().unwrap();
        let tool_result = payload["messages"][2]["content"][0]["content"]
            .as_str()
            .unwrap();
        assert!(system_text.contains(&mrn_surrogate));
        assert!(tool_result.contains(&mrn_surrogate));
    }

    #[test]
    fn scrubs_openai_instructions_and_tool_messages() {
        let detector = Detector::new();
        let mut vault = Vault::with_seed(456);
        let mut payload: Value =
            serde_json::from_str(include_str!("../fixtures/openai_request.json")).unwrap();

        let report = scrub_json_payload(&mut payload, &detector, &mut vault);
        assert!(report.total_replacements >= 4);

        let serialized = serde_json::to_string(&payload).unwrap();
        assert!(!serialized.contains("ops.team@example-fintech.test"));
        assert!(!serialized.contains("sk-proj-SYNTHETIC"));
        assert!(!serialized.contains("MRN-99102488"));
        assert!(!serialized.contains("10.24.18.92"));
        assert!(serialized.contains("__PHI_"));

        let email_surrogate = vault.tokenize("ops.team@example-fintech.test");
        let instructions = payload["instructions"].as_str().unwrap();
        let tool_content = payload["messages"][1]["content"].as_str().unwrap();
        assert!(instructions.contains(&email_surrogate));
        assert!(tool_content.contains(&email_surrogate));
    }
}
