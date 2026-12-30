//! Option A (Default) Tool-Call Rehydration: Buffer & Rehydrate on Block Stop.
//!
//! Collects streaming JSON argument fragments (`input_json_delta` for Anthropic,
//! `tool_calls[].function.arguments` for OpenAI) per `(request_id, index)`,
//! parses the complete JSON payload at block stop, recursively rehydrates **only
//! JSON string values** (preserving valid escaping for `"`, `\`, `\n`, `\t`),
//! and re-serializes cleanly.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::vault::Vault;

/// Recursively walks a JSON value and replaces surrogates inside string values only.
/// When an object contains a JSON-encoded `"arguments"` string (OpenAI / Codex
/// Responses API), rehydrates that inner JSON with proper escaping too.
pub fn rehydrate_json_strings(value: &mut Value, vault: &Vault) {
    rehydrate_json_strings_with_guard(value, vault, true);
}

/// Same as `rehydrate_json_strings`, with an explicit toggle for the tool-call egress guard.
pub fn rehydrate_json_strings_with_guard(value: &mut Value, vault: &Vault, egress_guard: bool) {
    match value {
        Value::String(s) => {
            let restored = vault.replace_surrogates(s);
            if restored != *s {
                *s = restored;
            }
        }
        Value::Array(items) => {
            for item in items {
                rehydrate_json_strings_with_guard(item, vault, egress_guard);
            }
        }
        Value::Object(map) => {
            for (key, val) in map.iter_mut() {
                if key == "arguments" {
                    if let Value::String(raw_args) = val {
                        let restored =
                            rehydrate_tool_json_with_guard(raw_args, vault, egress_guard);
                        if restored != *raw_args {
                            *raw_args = restored;
                        }
                        continue;
                    }
                }
                rehydrate_json_strings_with_guard(val, vault, egress_guard);
            }
        }
        _ => {}
    }
}

/// Parses a complete JSON argument string, rehydrates only string values, and
/// re-serializes valid JSON. If the egress guard is enabled and detects a
/// restored secret inside a risky network/exfiltration command, keeps the
/// placeholder masked.
pub fn rehydrate_tool_json(raw_json: &str, vault: &Vault) -> String {
    rehydrate_tool_json_with_guard(raw_json, vault, true)
}

/// Same as `rehydrate_tool_json`, with an explicit toggle for the tool-call egress guard.
pub fn rehydrate_tool_json_with_guard(raw_json: &str, vault: &Vault, egress_guard: bool) -> String {
    let rehydrated = match serde_json::from_str::<Value>(raw_json) {
        Ok(mut val) => {
            rehydrate_json_strings_with_guard(&mut val, vault, egress_guard);
            serde_json::to_string(&val).unwrap_or_else(|_| vault.replace_surrogates(raw_json))
        }
        Err(_) => vault.replace_surrogates(raw_json),
    };

    if egress_guard && crate::egress::check_tool_call_egress(raw_json, &rehydrated).is_some() {
        return raw_json.to_string();
    }

    rehydrated
}

/// Per-block buffer for streaming tool-call JSON fragments.
#[derive(Debug, Default)]
pub struct ToolCallBuffer {
    buffers: BTreeMap<(String, usize), String>,
}

impl ToolCallBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_fragment(&mut self, request_id: &str, index: usize, partial_json: &str) {
        self.buffers
            .entry((request_id.to_string(), index))
            .or_default()
            .push_str(partial_json);
    }

    pub fn has_buffer(&self, request_id: &str, index: usize) -> bool {
        self.buffers
            .get(&(request_id.to_string(), index))
            .map(|s| !s.is_empty())
            .unwrap_or(false)
    }

    /// Consumes the buffered JSON for `(request_id, index)` and returns the
    /// fully rehydrated JSON string.
    pub fn finish_and_rehydrate(
        &mut self,
        request_id: &str,
        index: usize,
        vault: &Vault,
    ) -> Option<String> {
        self.finish_and_rehydrate_with_guard(request_id, index, vault, true)
    }

    pub fn finish_and_rehydrate_with_guard(
        &mut self,
        request_id: &str,
        index: usize,
        vault: &Vault,
        egress_guard: bool,
    ) -> Option<String> {
        let raw = self.buffers.remove(&(request_id.to_string(), index))?;
        if raw.is_empty() {
            return None;
        }
        Some(rehydrate_tool_json_with_guard(&raw, vault, egress_guard))
    }

    /// Drains and rehydrates all buffered tool calls for a given `request_id`
    /// in ascending index order.
    pub fn drain_request(&mut self, request_id: &str, vault: &Vault) -> Vec<(usize, String)> {
        self.drain_request_with_guard(request_id, vault, true)
    }

    pub fn drain_request_with_guard(
        &mut self,
        request_id: &str,
        vault: &Vault,
        egress_guard: bool,
    ) -> Vec<(usize, String)> {
        let keys: Vec<(String, usize)> = self
            .buffers
            .keys()
            .filter(|(rid, _)| rid == request_id)
            .cloned()
            .collect();

        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(raw) = self.buffers.remove(&key) {
                if !raw.is_empty() {
                    out.push((
                        key.1,
                        rehydrate_tool_json_with_guard(&raw, vault, egress_guard),
                    ));
                }
            }
        }
        out
    }
}
