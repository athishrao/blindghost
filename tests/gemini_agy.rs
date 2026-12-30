use blindghost::config::Config;
use blindghost::detect::Detector;
use blindghost::proxy::resolve_upstream;
use blindghost::scrub::scrub_json_payload;
use blindghost::sse::StreamRehydrator;
use blindghost::vault::Vault;
use blindghost::wrapper::AgentKind;
use serde_json::{json, Value};

#[test]
fn agy_wrapper_and_gemini_routing_match_contract() {
    assert_eq!(AgentKind::Agy.binary_name(), "agy");
    assert_eq!(AgentKind::Agy.env_var(), "GOOGLE_GEMINI_BASE_URL");

    let cfg = Config::default();
    let (upstream, path) = resolve_upstream(&cfg, "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse");
    assert_eq!(upstream, cfg.gemini_upstream);
    assert_eq!(path, "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse");

    let (upstream, path) = resolve_upstream(&cfg, "/gemini/v1beta/models/gemini-2.5-flash:generateContent");
    assert_eq!(upstream, cfg.gemini_upstream);
    assert_eq!(path, "/v1beta/models/gemini-2.5-flash:generateContent");
}

#[test]
fn scrubs_gemini_system_instruction_contents_and_function_response() {
    let detector = Detector::new();
    let mut vault = Vault::with_seed(101);
    let mut payload = json!({
        "systemInstruction": {
            "parts": [{ "text": "Owner: ops@example.test" }]
        },
        "contents": [
            {
                "role": "user",
                "parts": [{ "text": "DB_PASSWORD=gemini_secret_pw" }]
            },
            {
                "role": "function",
                "parts": [{
                    "functionResponse": {
                        "name": "read_file",
                        "response": { "content": "redis://:cache_pw@localhost:6379" }
                    }
                }]
            }
        ],
        "tools": [{
            "functionDeclarations": [{
                "name": "lookup",
                "description": "Default SSN 123-45-6789"
            }]
        }]
    });

    let report = scrub_json_payload(&mut payload, &detector, &mut vault);
    assert!(report.total_replacements >= 4);
    let serialized = serde_json::to_string(&payload).unwrap();
    assert!(!serialized.contains("ops@example.test"));
    assert!(!serialized.contains("gemini_secret_pw"));
    assert!(!serialized.contains("cache_pw"));
    assert!(!serialized.contains("123-45-6789"));
    assert_eq!(payload["contents"][1]["parts"][0]["functionResponse"]["name"], "read_file");
    assert_eq!(payload["tools"][0]["functionDeclarations"][0]["name"], "lookup");
}

#[test]
fn rehydrates_gemini_sse_text_and_function_call_args() {
    let mut vault = Vault::with_seed(202);
    let tok = vault.tokenize("DB_PASSWORD=gemini_secret_pw");

    let ev1 = json!({
        "candidates": [{
            "index": 0,
            "content": { "role": "model", "parts": [{ "text": format!("Set {}", &tok[..5]) }] }
        }]
    });
    let ev2 = json!({
        "candidates": [{
            "index": 0,
            "content": {
                "role": "model",
                "parts": [
                    { "text": format!("{} now", &tok[5..]) },
                    { "functionCall": { "name": "write_file", "args": { "content": tok } } }
                ]
            },
            "finishReason": "STOP"
        }]
    });

    let sse = format!("data: {ev1}\n\ndata: {ev2}\n\n");
    let mut r = StreamRehydrator::new("req-gemini");
    let mut out = r.push_chunk(sse.as_bytes(), &vault);
    out.extend_from_slice(&r.finish(&vault));
    let out_str = String::from_utf8(out).unwrap();

    let mut text = String::new();
    let mut restored_arg = None;
    for block in out_str.split("\n\n") {
        if let Some(data) = block.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data).unwrap();
            for part in v["candidates"][0]["content"]["parts"].as_array().unwrap() {
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    text.push_str(t);
                }
                if let Some(c) = part["functionCall"]["args"]["content"].as_str() {
                    restored_arg = Some(c.to_string());
                }
            }
        }
    }

    assert_eq!(text, "Set DB_PASSWORD=gemini_secret_pw now");
    assert_eq!(restored_arg.as_deref(), Some("DB_PASSWORD=gemini_secret_pw"));
}
