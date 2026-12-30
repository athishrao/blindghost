use blindghost::sse::{trailing_sentinel_prefix_len, SlidingRehydrator, SseFramer, StreamRehydrator};
use blindghost::vault::Vault;
use serde_json::Value;

fn collect_anthropic_text_by_index(sse_bytes: &[u8]) -> std::collections::BTreeMap<usize, String> {
    let text = String::from_utf8(sse_bytes.to_vec()).unwrap();
    let mut out: std::collections::BTreeMap<usize, String> = std::collections::BTreeMap::new();

    for block in text.split("\n\n") {
        for line in block.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if v.get("type").and_then(Value::as_str) == Some("content_block_delta")
                        && v["delta"]["type"].as_str() == Some("text_delta")
                    {
                        let idx = v["index"].as_u64().unwrap_or(0) as usize;
                        let chunk = v["delta"]["text"].as_str().unwrap_or("");
                        out.entry(idx).or_default().push_str(chunk);
                    }
                }
            }
        }
    }
    out
}

fn collect_anthropic_tool_json_by_index(sse_bytes: &[u8]) -> std::collections::BTreeMap<usize, String> {
    let text = String::from_utf8(sse_bytes.to_vec()).unwrap();
    let mut out: std::collections::BTreeMap<usize, String> = std::collections::BTreeMap::new();

    for block in text.split("\n\n") {
        for line in block.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if v.get("type").and_then(Value::as_str) == Some("content_block_delta")
                        && v["delta"]["type"].as_str() == Some("input_json_delta")
                    {
                        let idx = v["index"].as_u64().unwrap_or(0) as usize;
                        let chunk = v["delta"]["partial_json"].as_str().unwrap_or("");
                        out.entry(idx).or_default().push_str(chunk);
                    }
                }
            }
        }
    }
    out
}

#[test]
fn sliding_rehydrator_handles_split_token_and_literal_tail() {
    let mut vault = Vault::with_seed(1);
    let tok = vault.tokenize("123-45-6789");
    let part1 = &tok[..4];
    let part2 = &tok[4..8];
    let part3 = &tok[8..];

    let mut r = SlidingRehydrator::new();
    let mut emitted = String::new();
    emitted.push_str(&r.push(&format!("SSN: {part1}"), &vault));
    emitted.push_str(&r.push(part2, &vault));
    emitted.push_str(&r.push(&format!("{part3}! Literal tail: __PHI_"), &vault));
    assert!(r.has_pending());
    emitted.push_str(&r.flush());

    assert_eq!(emitted, "SSN: 123-45-6789! Literal tail: __PHI_");
}

#[test]
fn trailing_prefix_detection_is_exact() {
    assert_eq!(trailing_sentinel_prefix_len("hello"), 0);
    assert_eq!(trailing_sentinel_prefix_len("hello _"), 1);
    assert_eq!(trailing_sentinel_prefix_len("hello __"), 2);
    assert_eq!(trailing_sentinel_prefix_len("hello __P"), 3);
    assert_eq!(trailing_sentinel_prefix_len("hello __PHI_a1"), 8);
    assert_eq!(trailing_sentinel_prefix_len("hello __PHI_a1b2c3_"), 13);
    // Trailing `__` of an unknown complete token can still start the next sentinel.
    assert_eq!(trailing_sentinel_prefix_len("hello __PHI_a1b2c3__"), 2);
    assert_eq!(trailing_sentinel_prefix_len("hello __PHI_a1b2c3__ "), 0);
    // Invalid hex breaks prefix match.
    assert_eq!(trailing_sentinel_prefix_len("hello __PHI_z"), 0);
}

#[test]
fn framer_handles_mid_utf8_and_crlf_delimiters() {
    let event = "event: message\r\ndata: {\"text\":\"café 🚀\"}\r\n\r\n";
    let bytes = event.as_bytes();
    let mut framer = SseFramer::new();
    let mut events = Vec::new();

    // Feed 1 byte at a time to split every multi-byte UTF-8 character and delimiter.
    for b in bytes {
        events.extend(framer.push(&[*b]));
    }
    assert!(framer.finish().is_none());
    assert_eq!(events.len(), 1);
    assert_eq!(events[0], event);
}

#[test]
fn stream_rehydrator_handles_interleaved_blocks_and_split_chunks() {
    let mut vault = Vault::with_seed(42);
    let ssn_tok = vault.tokenize("123-45-6789");
    let mrn_tok = vault.tokenize("MRN-00482917");

    let sse = format!(
        "event: content_block_delta\n\
data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"A:{}\"}}}}\n\n\
event: content_block_delta\n\
data: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"text_delta\",\"text\":\"B:{}\"}}}}\n\n\
event: content_block_delta\n\
data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{} end\"}}}}\n\n\
event: content_block_delta\n\
data: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{} tail __PH\"}}}}\n\n\
event: content_block_stop\n\
data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n\
event: content_block_stop\n\
data: {{\"type\":\"content_block_stop\",\"index\":1}}\n\n\
event: message_stop\n\
data: {{\"type\":\"message_stop\"}}\n\n",
        &ssn_tok[..4],
        &mrn_tok[..5],
        &ssn_tok[4..],
        &mrn_tok[5..],
    );

    let mut rehydrator = StreamRehydrator::new("req-interleaved");
    let mut out = Vec::new();
    // Feed in awkward 7-byte chunks to split JSON lines mid-stream.
    for chunk in sse.as_bytes().chunks(7) {
        out.extend_from_slice(&rehydrator.push_chunk(chunk, &vault));
    }
    out.extend_from_slice(&rehydrator.finish(&vault));

    let text_by_idx = collect_anthropic_text_by_index(&out);
    assert_eq!(text_by_idx.get(&0).map(String::as_str), Some("A:123-45-6789 end"));
    assert_eq!(
        text_by_idx.get(&1).map(String::as_str),
        Some("B:MRN-00482917 tail __PH")
    );
}

#[test]
fn stream_rehydrator_rehydrates_anthropic_tool_call_on_block_stop() {
    let mut vault = Vault::with_seed(99);
    let secret = "line1\n\"quoted\"\t\\slash";
    let tok = vault.tokenize(secret);

    let sse = format!(
        "event: content_block_delta\n\
data: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{{\\\"content\\\":\\\"{}\"}}}}\n\n\
event: content_block_delta\n\
data: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{}\\\"}}\"}}}}\n\n\
event: content_block_stop\n\
data: {{\"type\":\"content_block_stop\",\"index\":1}}\n\n",
        &tok[..5],
        &tok[5..],
    );

    let mut rehydrator = StreamRehydrator::new("req-tool");
    let mut out = rehydrator.push_chunk(sse.as_bytes(), &vault);
    out.extend_from_slice(&rehydrator.finish(&vault));

    let tool_json = collect_anthropic_tool_json_by_index(&out);
    let parsed: Value = serde_json::from_str(tool_json.get(&1).unwrap()).unwrap();
    assert_eq!(parsed["content"], secret);
}

#[test]
fn stream_rehydrator_handles_openai_done_and_tool_calls() {
    let mut vault = Vault::with_seed(77);
    let email = "ops@example-health.test";
    let email_tok = vault.tokenize(email);
    let note = "say \"hi\"\nnow";
    let note_tok = vault.tokenize(note);

    let chunk1 = serde_json::json!({
        "id": "chat_1",
        "choices": [{
            "index": 0,
            "delta": { "content": format!("Mail {}", &email_tok[..4]) },
            "finish_reason": null
        }]
    });
    let chunk2 = serde_json::json!({
        "id": "chat_1",
        "choices": [{
            "index": 0,
            "delta": {
                "content": &email_tok[4..],
                "tool_calls": [{
                    "index": 0,
                    "function": { "arguments": format!("{{\"note\":\"{}", &note_tok[..6]) }
                }]
            },
            "finish_reason": null
        }]
    });
    let chunk3 = serde_json::json!({
        "id": "chat_1",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": { "arguments": format!("{}\"}}", &note_tok[6..]) }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });

    let sse = format!(
        "data: {chunk1}\n\ndata: {chunk2}\n\ndata: {chunk3}\n\ndata: [DONE]\n\n"
    );

    let mut rehydrator = StreamRehydrator::new("req-openai");
    let mut out = rehydrator.push_chunk(sse.as_bytes(), &vault);
    out.extend_from_slice(&rehydrator.finish(&vault));
    let out_str = String::from_utf8(out).unwrap();

    assert!(out_str.contains("data: [DONE]\n\n"));

    let mut text = String::new();
    let mut found_tool_args = None;
    for block in out_str.split("\n\n") {
        if let Some(data) = block.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(data).unwrap();
            if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                text.push_str(c);
            }
            if let Some(tcs) = v["choices"][0]["delta"]["tool_calls"].as_array() {
                if let Some(args) = tcs[0]["function"]["arguments"].as_str() {
                    if !args.is_empty() {
                        found_tool_args = Some(args.to_string());
                    }
                }
            }
        }
    }

    assert_eq!(text, format!("Mail {email}"));
    let parsed_args: Value = serde_json::from_str(&found_tool_args.unwrap()).unwrap();
    assert_eq!(parsed_args["note"], note);
}

#[test]
fn stream_rehydrator_handles_codex_responses_api_events() {
    let mut vault = Vault::with_seed(55);
    let secret = "postgres://app:hunter2@db.internal:5432/prod";
    let tok = vault.tokenize(secret);
    let args_tok = vault.tokenize("DB_PASSWORD=topsecretvalue");

    let ev1 = serde_json::json!({
        "type": "response.output_text.delta",
        "output_index": 0,
        "delta": format!("URL: {}", &tok[..5])
    });
    let ev2 = serde_json::json!({
        "type": "response.output_text.delta",
        "output_index": 0,
        "delta": format!("{} ok", &tok[5..])
    });
    let ev3 = serde_json::json!({
        "type": "response.function_call_arguments.delta",
        "output_index": 1,
        "delta": format!("{{\"env\":\"{}", &args_tok[..6])
    });
    let ev4 = serde_json::json!({
        "type": "response.function_call_arguments.done",
        "output_index": 1,
        "arguments": format!("{{\"env\":\"{args_tok}\"}}")
    });
    let ev5 = serde_json::json!({
        "type": "response.completed"
    });

    let sse = format!(
        "event: response.output_text.delta\ndata: {ev1}\n\n\
event: response.output_text.delta\ndata: {ev2}\n\n\
event: response.function_call_arguments.delta\ndata: {ev3}\n\n\
event: response.function_call_arguments.done\ndata: {ev4}\n\n\
event: response.completed\ndata: {ev5}\n\n"
    );

    let mut rehydrator = StreamRehydrator::new("req-codex");
    let mut out = rehydrator.push_chunk(sse.as_bytes(), &vault);
    out.extend_from_slice(&rehydrator.finish(&vault));
    let out_str = String::from_utf8(out).unwrap();

    assert!(out_str.contains(secret));
    assert!(out_str.contains("DB_PASSWORD=topsecretvalue"));
    assert!(!out_str.contains(&tok));
    assert!(!out_str.contains(&args_tok));
}
