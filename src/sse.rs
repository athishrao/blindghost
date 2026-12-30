//! Two-layer SSE streaming rehydration pipeline:
//! 1. **Layer 1 — SSE Protocol Framing (`SseFramer`):** Buffers raw TCP byte chunks
//!    and splits strictly on complete event delimiters (`\n\n` or `\r\n\r\n`).
//! 2. **Layer 2 — Sliding-Window Token Rehydration (`SlidingRehydrator`):** Keyed by
//!    `(request_id, content_block_index)`, replaces complete `__PHI_[a-f0-9]{6}__`
//!    tokens and holds back only a trailing partial sentinel prefix.
//!
//! Tool-call JSON deltas are routed through Option A (`ToolCallBuffer`).

use std::collections::HashMap;

use serde_json::{json, Value};

use crate::tool_calls::ToolCallBuffer;
use crate::vault::{Vault, SURROGATE_HEX_LEN, SURROGATE_PREFIX, SURROGATE_SUFFIX, SURROGATE_TOTAL_LEN};

/// Layer 1: Raw byte-level SSE event framer safe across split TCP chunks and
/// multi-byte UTF-8 boundaries.
#[derive(Debug, Default)]
pub struct SseFramer {
    buf: Vec<u8>,
}

impl SseFramer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds raw bytes and returns all complete SSE events (including their
    /// original delimiter `\n\n` or `\r\n\r\n`).
    pub fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(chunk);
        let mut events = Vec::new();

        while let Some((end, delim_len)) = find_sse_delimiter(&self.buf) {
            let total = end + delim_len;
            let raw_event: Vec<u8> = self.buf.drain(..total).collect();
            let text = String::from_utf8(raw_event)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
            events.push(text);
        }

        events
    }

    /// Flushes any trailing partial event bytes at EOF.
    pub fn finish(&mut self) -> Option<String> {
        if self.buf.is_empty() {
            return None;
        }
        let raw = std::mem::take(&mut self.buf);
        Some(String::from_utf8_lossy(&raw).into_owned())
    }
}

/// Finds the earliest `\n\n` or `\r\n\r\n` delimiter in `bytes`.
fn find_sse_delimiter(bytes: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'\n' && bytes[i + 1] == b'\n' {
            return Some((i, 2));
        }
        if i + 3 < bytes.len()
            && bytes[i] == b'\r'
            && bytes[i + 1] == b'\n'
            && bytes[i + 2] == b'\r'
            && bytes[i + 3] == b'\n'
        {
            return Some((i, 4));
        }
        i += 1;
    }
    None
}

/// Layer 2: Sliding-window token rehydrator for a single content block.
#[derive(Debug, Default)]
pub struct SlidingRehydrator {
    pending: String,
}

impl SlidingRehydrator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends `chunk`, replaces all complete known surrogates, holds back only
    /// a trailing partial sentinel prefix, and returns the safe text to emit now.
    pub fn push(&mut self, chunk: &str, vault: &Vault) -> String {
        self.pending.push_str(chunk);
        let replaced = vault.replace_surrogates(&self.pending);

        let holdback = trailing_sentinel_prefix_len(&replaced);
        let emit_len = replaced.len() - holdback;
        let emit = replaced[..emit_len].to_string();
        self.pending = replaced[emit_len..].to_string();
        emit
    }

    /// Flushes any remaining held-back bytes at block or stream end.
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }
}

/// Returns the byte length of the longest trailing suffix of `text` that is a
/// valid partial prefix of `__PHI_[a-f0-9]{6}__` (excluding a complete token).
pub fn trailing_sentinel_prefix_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let max_len = bytes.len().min(SURROGATE_TOTAL_LEN - 1);

    for len in (1..=max_len).rev() {
        let suffix = &bytes[bytes.len() - len..];
        if is_partial_sentinel_prefix(suffix) {
            return len;
        }
    }
    0
}

fn is_partial_sentinel_prefix(candidate: &[u8]) -> bool {
    let prefix = SURROGATE_PREFIX.as_bytes();
    let suffix = SURROGATE_SUFFIX.as_bytes();

    if candidate.is_empty() || candidate.len() >= SURROGATE_TOTAL_LEN {
        return false;
    }

    for (i, &b) in candidate.iter().enumerate() {
        if i < prefix.len() {
            if b != prefix[i] {
                return false;
            }
        } else if i < prefix.len() + SURROGATE_HEX_LEN {
            if !(b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
                return false;
            }
        } else {
            let s_idx = i - prefix.len() - SURROGATE_HEX_LEN;
            if s_idx >= suffix.len() || b != suffix[s_idx] {
                return false;
            }
        }
    }

    true
}

/// Full streaming SSE rehydrator combining Layer 1 framing, Layer 2 per-block
/// sliding-window rehydration, and Option A tool-call buffering.
#[derive(Debug)]
pub struct StreamRehydrator {
    request_id: String,
    framer: SseFramer,
    text_states: HashMap<(String, usize), SlidingRehydrator>,
    tool_buffers: ToolCallBuffer,
    egress_guard: bool,
}

impl StreamRehydrator {
    pub fn new(request_id: impl Into<String>) -> Self {
        Self::with_egress_guard(request_id, true)
    }

    pub fn with_egress_guard(request_id: impl Into<String>, egress_guard: bool) -> Self {
        Self {
            request_id: request_id.into(),
            framer: SseFramer::new(),
            text_states: HashMap::new(),
            tool_buffers: ToolCallBuffer::new(),
            egress_guard,
        }
    }

    /// Processes an incoming raw byte chunk and returns rehydrated SSE bytes.
    pub fn push_chunk(&mut self, chunk: &[u8], vault: &Vault) -> Vec<u8> {
        let mut out = String::new();
        for event in self.framer.push(chunk) {
            out.push_str(&self.process_event(&event, vault));
        }
        out.into_bytes()
    }

    /// Flushes any trailing framed bytes and pending sliding-window buffers at EOF.
    pub fn finish(&mut self, vault: &Vault) -> Vec<u8> {
        let mut out = String::new();
        if let Some(tail) = self.framer.finish() {
            out.push_str(&self.process_event(&tail, vault));
        }
        out.push_str(&self.flush_all_pending(vault));
        out.into_bytes()
    }

    fn process_event(&mut self, raw_event: &str, vault: &Vault) -> String {
        let (body, delim) = split_trailing_delimiter(raw_event);
        let mut prefix_lines: Vec<&str> = Vec::new();
        let mut data_lines: Vec<&str> = Vec::new();

        for line in body.split('\n') {
            let clean = line.strip_suffix('\r').unwrap_or(line);
            if let Some(rest) = clean.strip_prefix("data:") {
                let payload = rest.strip_prefix(' ').unwrap_or(rest);
                data_lines.push(payload);
            } else {
                prefix_lines.push(clean);
            }
        }

        // No `data:` line (comments, keep-alives, bare headers): pass through untouched.
        if data_lines.is_empty() {
            return raw_event.to_string();
        }

        let data_payload = data_lines.join("\n");
        let line_sep = if delim == "\r\n\r\n" { "\r\n" } else { "\n" };

        // OpenAI `[DONE]` sentinel: flush all pending buffers first, then emit `[DONE]`.
        if data_payload.trim() == "[DONE]" {
            let mut out = self.flush_all_pending(vault);
            out.push_str(&format_sse_event(&prefix_lines, "[DONE]", line_sep, delim));
            return out;
        }

        let Ok(mut json) = serde_json::from_str::<Value>(&data_payload) else {
            return raw_event.to_string();
        };

        // Dispatch Anthropic & Codex Responses API events by `type`.
        if let Some(event_type) = json.get("type").and_then(Value::as_str).map(str::to_string) {
            if event_type.starts_with("response.") {
                return self.process_responses_api_event(
                    &event_type,
                    &mut json,
                    &prefix_lines,
                    line_sep,
                    delim,
                    vault,
                );
            }
            return self.process_anthropic_event(&event_type, &mut json, &prefix_lines, line_sep, delim, vault);
        }

        // Dispatch OpenAI streaming chunks by `choices[]`.
        if json.get("choices").is_some() {
            return self.process_openai_event(&mut json, &prefix_lines, line_sep, delim, vault);
        }

        // Dispatch Gemini streaming chunks by `candidates[]`.
        if json.get("candidates").is_some() {
            return self.process_gemini_event(&mut json, &prefix_lines, line_sep, delim, vault);
        }

        raw_event.to_string()
    }

    fn process_responses_api_event(
        &mut self,
        event_type: &str,
        json: &mut Value,
        prefix_lines: &[&str],
        line_sep: &str,
        delim: &str,
        vault: &Vault,
    ) -> String {
        let output_index = json
            .get("output_index")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;

        match event_type {
            "response.output_text.delta" => {
                if let Some(delta) = json.get("delta").and_then(Value::as_str) {
                    let key = (self.request_id.clone(), output_index);
                    let emitted = self
                        .text_states
                        .entry(key)
                        .or_default()
                        .push(delta, vault);
                    json["delta"] = Value::String(emitted);
                }
                let serialized = serde_json::to_string(json).unwrap_or_default();
                format_sse_event(prefix_lines, &serialized, line_sep, delim)
            }
            "response.output_text.done" => {
                let key = (self.request_id.clone(), output_index);
                let mut out = String::new();
                if let Some(state) = self.text_states.get_mut(&key) {
                    let flushed = state.flush();
                    if !flushed.is_empty() {
                        let delta_event = json!({
                            "type": "response.output_text.delta",
                            "output_index": output_index,
                            "delta": flushed
                        });
                        let delta_json = serde_json::to_string(&delta_event).unwrap();
                        out.push_str(&format_sse_event(
                            &["event: response.output_text.delta"],
                            &delta_json,
                            line_sep,
                            delim,
                        ));
                    }
                }
                if let Some(text) = json.get("text").and_then(Value::as_str) {
                    json["text"] = Value::String(vault.replace_surrogates(text));
                }
                let serialized = serde_json::to_string(json).unwrap_or_default();
                out.push_str(&format_sse_event(prefix_lines, &serialized, line_sep, delim));
                out
            }
            "response.output_item.done" => {
                // Rehydrate complete tool call / message item including nested JSON `arguments`.
                crate::tool_calls::rehydrate_json_strings_with_guard(json, vault, self.egress_guard);
                let serialized = serde_json::to_string(json).unwrap_or_default();
                format_sse_event(prefix_lines, &serialized, line_sep, delim)
            }
            "response.function_call_arguments.delta" => {
                if let Some(delta) = json.get("delta").and_then(Value::as_str) {
                    self.tool_buffers
                        .push_fragment(&self.request_id, output_index, delta);
                }
                // Option A: suppress fragment until `response.function_call_arguments.done`.
                String::new()
            }
            "response.function_call_arguments.done" => {
                // Drain any buffered fragments for this output index.
                let buffered = self.tool_buffers.finish_and_rehydrate_with_guard(
                    &self.request_id,
                    output_index,
                    vault,
                    self.egress_guard,
                );
                let restored = if let Some(args) = json.get("arguments").and_then(Value::as_str) {
                    crate::tool_calls::rehydrate_tool_json_with_guard(args, vault, self.egress_guard)
                } else {
                    buffered.unwrap_or_default()
                };

                let mut out = String::new();
                if !restored.is_empty() {
                    let synth = json!({
                        "type": "response.function_call_arguments.delta",
                        "output_index": output_index,
                        "delta": restored
                    });
                    let synth_json = serde_json::to_string(&synth).unwrap();
                    out.push_str(&format_sse_event(
                        &["event: response.function_call_arguments.delta"],
                        &synth_json,
                        line_sep,
                        delim,
                    ));
                    json["arguments"] = Value::String(restored);
                }

                let serialized = serde_json::to_string(json).unwrap_or_default();
                out.push_str(&format_sse_event(prefix_lines, &serialized, line_sep, delim));
                out
            }
            "response.completed" | "response.done" => {
                let mut out = self.flush_all_pending(vault);
                crate::tool_calls::rehydrate_json_strings_with_guard(json, vault, self.egress_guard);
                let serialized = serde_json::to_string(json).unwrap_or_default();
                out.push_str(&format_sse_event(prefix_lines, &serialized, line_sep, delim));
                out
            }
            _ => {
                let serialized = serde_json::to_string(json).unwrap_or_default();
                format_sse_event(prefix_lines, &serialized, line_sep, delim)
            }
        }
    }

    fn process_anthropic_event(
        &mut self,
        event_type: &str,
        json: &mut Value,
        prefix_lines: &[&str],
        line_sep: &str,
        delim: &str,
        vault: &Vault,
    ) -> String {
        match event_type {
            "content_block_delta" => {
                let index = json.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let delta_type = json
                    .get("delta")
                    .and_then(|d| d.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or("");

                match delta_type {
                    "text_delta" => {
                        if let Some(text) = json
                            .get("delta")
                            .and_then(|d| d.get("text"))
                            .and_then(Value::as_str)
                        {
                            let key = (self.request_id.clone(), index);
                            let emitted = self
                                .text_states
                                .entry(key)
                                .or_default()
                                .push(text, vault);
                            json["delta"]["text"] = Value::String(emitted);
                        }
                        let serialized = serde_json::to_string(json).unwrap_or_default();
                        format_sse_event(prefix_lines, &serialized, line_sep, delim)
                    }
                    "input_json_delta" => {
                        if let Some(partial) = json
                            .get("delta")
                            .and_then(|d| d.get("partial_json"))
                            .and_then(Value::as_str)
                        {
                            self.tool_buffers
                                .push_fragment(&self.request_id, index, partial);
                        }
                        // Option A: suppress fragment until `content_block_stop`.
                        String::new()
                    }
                    _ => {
                        let serialized = serde_json::to_string(json).unwrap_or_default();
                        format_sse_event(prefix_lines, &serialized, line_sep, delim)
                    }
                }
            }
            "content_block_stop" => {
                let index = json.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let mut out = String::new();

                // Flush pending text for this block first.
                let key = (self.request_id.clone(), index);
                if let Some(state) = self.text_states.get_mut(&key) {
                    let flushed = state.flush();
                    if !flushed.is_empty() {
                        let delta_event = json!({
                            "type": "content_block_delta",
                            "index": index,
                            "delta": { "type": "text_delta", "text": flushed }
                        });
                        let delta_json = serde_json::to_string(&delta_event).unwrap();
                        out.push_str(&format_sse_event(
                            &["event: content_block_delta"],
                            &delta_json,
                            line_sep,
                            delim,
                        ));
                    }
                }

                // Option A: emit single rehydrated `input_json_delta` before stop event.
                if let Some(rehydrated_json) =
                    self.tool_buffers
                        .finish_and_rehydrate_with_guard(&self.request_id, index, vault, self.egress_guard)
                {
                    let delta_event = json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": { "type": "input_json_delta", "partial_json": rehydrated_json }
                    });
                    let delta_json = serde_json::to_string(&delta_event).unwrap();
                    out.push_str(&format_sse_event(
                        &["event: content_block_delta"],
                        &delta_json,
                        line_sep,
                        delim,
                    ));
                }

                let serialized = serde_json::to_string(json).unwrap_or_default();
                out.push_str(&format_sse_event(prefix_lines, &serialized, line_sep, delim));
                out
            }
            "message_stop" => {
                let mut out = self.flush_all_pending(vault);
                let serialized = serde_json::to_string(json).unwrap_or_default();
                out.push_str(&format_sse_event(prefix_lines, &serialized, line_sep, delim));
                out
            }
            _ => {
                let serialized = serde_json::to_string(json).unwrap_or_default();
                format_sse_event(prefix_lines, &serialized, line_sep, delim)
            }
        }
    }

    fn process_gemini_event(
        &mut self,
        json: &mut Value,
        prefix_lines: &[&str],
        line_sep: &str,
        delim: &str,
        vault: &Vault,
    ) -> String {
        if let Some(candidates) = json.get_mut("candidates").and_then(Value::as_array_mut) {
            for (fallback_idx, cand) in candidates.iter_mut().enumerate() {
                let cand_idx = cand
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(fallback_idx);
                let has_finish = cand
                    .get("finishReason")
                    .and_then(Value::as_str)
                    .is_some();

                if let Some(parts) = cand
                    .get_mut("content")
                    .and_then(|c| c.get_mut("parts"))
                    .and_then(Value::as_array_mut)
                {
                    for part in parts.iter_mut() {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            let key = (self.request_id.clone(), cand_idx);
                            let mut emitted = self
                                .text_states
                                .entry(key.clone())
                                .or_default()
                                .push(text, vault);
                            if has_finish {
                                if let Some(state) = self.text_states.get_mut(&key) {
                                    emitted.push_str(&state.flush());
                                }
                            }
                            part["text"] = Value::String(emitted);
                        }
                        if let Some(args) = part
                            .get_mut("functionCall")
                            .and_then(|fc| fc.get_mut("args"))
                        {
                            crate::tool_calls::rehydrate_json_strings_with_guard(args, vault, self.egress_guard);
                        }
                    }
                } else if has_finish {
                    let key = (self.request_id.clone(), cand_idx);
                    if let Some(state) = self.text_states.get_mut(&key) {
                        let flushed = state.flush();
                        if !flushed.is_empty() {
                            cand["content"] = json!({
                                "role": "model",
                                "parts": [{ "text": flushed }]
                            });
                        }
                    }
                }
            }
        }

        let serialized = serde_json::to_string(json).unwrap_or_default();
        format_sse_event(prefix_lines, &serialized, line_sep, delim)
    }

    fn process_openai_event(
        &mut self,
        json: &mut Value,
        prefix_lines: &[&str],
        line_sep: &str,
        delim: &str,
        vault: &Vault,
    ) -> String {
        let mut flushed_tool_calls: Vec<(usize, String)> = Vec::new();
        let mut saw_finish_reason = false;

        if let Some(choices) = json.get_mut("choices").and_then(Value::as_array_mut) {
            for choice in choices.iter_mut() {
                let choice_idx = choice.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let finish_reason = choice
                    .get("finish_reason")
                    .and_then(Value::as_str)
                    .map(str::to_string);

                // Buffer streaming tool call argument fragments.
                if let Some(delta) = choice.get_mut("delta").and_then(Value::as_object_mut) {
                    if let Some(content) = delta.get("content").and_then(Value::as_str) {
                        let key = (self.request_id.clone(), choice_idx);
                        let mut emitted = self
                            .text_states
                            .entry(key.clone())
                            .or_default()
                            .push(content, vault);
                        if finish_reason.is_some() {
                            if let Some(state) = self.text_states.get_mut(&key) {
                                emitted.push_str(&state.flush());
                            }
                        }
                        delta.insert("content".to_string(), Value::String(emitted));
                    }

                    if let Some(tool_calls) =
                        delta.get_mut("tool_calls").and_then(Value::as_array_mut)
                    {
                        for tc in tool_calls.iter_mut() {
                            let tc_idx =
                                tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                            if let Some(func) = tc.get_mut("function").and_then(Value::as_object_mut)
                            {
                                if let Some(args) =
                                    func.get("arguments").and_then(Value::as_str)
                                {
                                    self.tool_buffers
                                        .push_fragment(&self.request_id, tc_idx, args);
                                    // Option A: suppress partial arguments until finish_reason.
                                    func.insert("arguments".to_string(), Value::String(String::new()));
                                }
                            }
                        }
                    }
                }

                if let Some(reason) = finish_reason {
                    saw_finish_reason = true;
                    let key = (self.request_id.clone(), choice_idx);
                    if let Some(state) = self.text_states.get_mut(&key) {
                        let flushed = state.flush();
                        if !flushed.is_empty() {
                            if let Some(delta) =
                                choice.get_mut("delta").and_then(Value::as_object_mut)
                            {
                                let existing = delta
                                    .get("content")
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                delta.insert(
                                    "content".to_string(),
                                    Value::String(format!("{existing}{flushed}")),
                                );
                            }
                        }
                    }
                    if reason == "tool_calls" {
                        flushed_tool_calls = self.tool_buffers.drain_request_with_guard(&self.request_id, vault, self.egress_guard);
                    }
                }
            }
        }

        let mut out = String::new();

        // Emit rehydrated tool calls right before the `finish_reason: "tool_calls"` chunk.
        if !flushed_tool_calls.is_empty() {
            let id = json.get("id").and_then(Value::as_str).unwrap_or("");
            let tc_array: Vec<Value> = flushed_tool_calls
                .into_iter()
                .map(|(idx, args)| {
                    json!({
                        "index": idx,
                        "function": { "arguments": args }
                    })
                })
                .collect();
            let synth = json!({
                "id": id,
                "choices": [{
                    "index": 0,
                    "delta": { "tool_calls": tc_array },
                    "finish_reason": null
                }]
            });
            let synth_json = serde_json::to_string(&synth).unwrap();
            out.push_str(&format_sse_event(prefix_lines, &synth_json, line_sep, delim));
        }

        if saw_finish_reason {
            // Drain any orphaned tool buffers on non-tool_calls finish reasons as well.
            let remaining = self.tool_buffers.drain_request_with_guard(&self.request_id, vault, self.egress_guard);
            if !remaining.is_empty() {
                let id = json.get("id").and_then(Value::as_str).unwrap_or("");
                let tc_array: Vec<Value> = remaining
                    .into_iter()
                    .map(|(idx, args)| {
                        json!({
                            "index": idx,
                            "function": { "arguments": args }
                        })
                    })
                    .collect();
                let synth = json!({
                    "id": id,
                    "choices": [{
                        "index": 0,
                        "delta": { "tool_calls": tc_array },
                        "finish_reason": null
                    }]
                });
                let synth_json = serde_json::to_string(&synth).unwrap();
                out.push_str(&format_sse_event(prefix_lines, &synth_json, line_sep, delim));
            }
        }

        let serialized = serde_json::to_string(json).unwrap_or_default();
        out.push_str(&format_sse_event(prefix_lines, &serialized, line_sep, delim));
        out
    }

    fn flush_all_pending(&mut self, vault: &Vault) -> String {
        let mut out = String::new();
        let mut keys: Vec<(String, usize)> = self.text_states.keys().cloned().collect();
        keys.sort();

        for key in keys {
            if let Some(state) = self.text_states.get_mut(&key) {
                let flushed = state.flush();
                if !flushed.is_empty() {
                    let event = json!({
                        "type": "content_block_delta",
                        "index": key.1,
                        "delta": { "type": "text_delta", "text": flushed }
                    });
                    let serialized = serde_json::to_string(&event).unwrap();
                    out.push_str(&format_sse_event(
                        &["event: content_block_delta"],
                        &serialized,
                        "\n",
                        "\n\n",
                    ));
                }
            }
        }

        let remaining_tools = self.tool_buffers.drain_request_with_guard(&self.request_id, vault, self.egress_guard);
        for (idx, rehydrated_json) in remaining_tools {
            let event = json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": { "type": "input_json_delta", "partial_json": rehydrated_json }
            });
            let serialized = serde_json::to_string(&event).unwrap();
            out.push_str(&format_sse_event(
                &["event: content_block_delta"],
                &serialized,
                "\n",
                "\n\n",
            ));
        }

        out
    }
}

fn split_trailing_delimiter(event: &str) -> (&str, &str) {
    if let Some(body) = event.strip_suffix("\r\n\r\n") {
        (body, "\r\n\r\n")
    } else if let Some(body) = event.strip_suffix("\n\n") {
        (body, "\n\n")
    } else {
        (event, "\n\n")
    }
}

fn format_sse_event(prefix_lines: &[&str], data: &str, line_sep: &str, delim: &str) -> String {
    let mut out = String::new();
    for line in prefix_lines {
        out.push_str(line);
        out.push_str(line_sep);
    }
    out.push_str("data: ");
    out.push_str(data);
    out.push_str(delim);
    out
}
