use std::pin::Pin;
use std::sync::{Arc, Mutex};

use blindghost::config::Config;
use blindghost::detect::Detector;
use blindghost::proxy::{start_proxy, ProxyBody};
use blindghost::scrub::scrub_json_payload;
use blindghost::sse::StreamRehydrator;
use blindghost::vault::Vault;
use hyper::body::{Body as _, Incoming};
use hyper::header::{CONTENT_LENGTH, CONTENT_TYPE, HOST};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tokio::net::{TcpListener, TcpStream};

#[test]
fn bug1_and_bug2_env_config_and_redis_secrets_fully_scrubbed() {
    let detector = Detector::new();
    let cases = [
        ("SECRET_KEY=top_secret_key_val", "top_secret_key_val"),
        ("STRIPE_SECRET_KEY=rk_test_synth_999999", "rk_test_synth_999999"),
        ("GITHUB_TOKEN=custom_gh_token_12345", "custom_gh_token_12345"),
        ("db_password=lower_pw_value", "lower_pw_value"),
        ("password: yaml_pw_value", "yaml_pw_value"),
        (r#"{"password": "json_pw_value"}"#, "json_pw_value"),
        ("redis://:redis_pass_99@localhost:6379", "redis_pass_99"),
        (r#"DB_PASSWORD="correct horse battery""#, "horse battery"),
        ("DB_PASSWORD=before#afterhash", "afterhash"),
    ];

    for (input, secret_part) in cases {
        let mut vault = Vault::with_seed(1);
        let mut payload = json!({ "messages": [{ "role": "user", "content": input }] });
        scrub_json_payload(&mut payload, &detector, &mut vault);
        let seen = payload["messages"][0]["content"].as_str().unwrap();
        assert!(
            !seen.contains(secret_part),
            "secret fragment '{secret_part}' leaked in '{seen}' (from '{input}')"
        );
    }
}

#[test]
fn bug5_normal_code_os_environ_is_not_mangled() {
    let detector = Detector::new();
    let mut vault = Vault::with_seed(2);
    let code = r#"API_KEY = os.environ["API_KEY"]"#;
    let mut payload = json!({ "messages": [{ "role": "user", "content": code }] });
    let report = scrub_json_payload(&mut payload, &detector, &mut vault);
    assert_eq!(report.total_replacements, 0);
    assert_eq!(payload["messages"][0]["content"], code);
}

#[test]
fn bug4_codex_output_item_done_and_completed_are_rehydrated() {
    let mut vault = Vault::with_seed(3);
    let tok = vault.tokenize("DB_PASSWORD=supersecret");

    let item_done = json!({
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "function_call",
            "name": "write_file",
            "arguments": format!("{{\"content\":\"{tok}\"}}")
        }
    });
    let completed = json!({
        "type": "response.completed",
        "response": {
            "output": [{
                "type": "function_call",
                "name": "write_file",
                "arguments": format!("{{\"content\":\"{tok}\"}}")
            }]
        }
    });

    let sse = format!(
        "event: response.output_item.done\ndata: {item_done}\n\n\
event: response.completed\ndata: {completed}\n\n"
    );

    let mut r = StreamRehydrator::new("req-codex-done");
    let mut out = r.push_chunk(sse.as_bytes(), &vault);
    out.extend_from_slice(&r.finish(&vault));
    let out_str = String::from_utf8(out).unwrap();

    assert!(!out_str.contains(&tok));
    assert!(out_str.contains("DB_PASSWORD=supersecret"));
}

#[test]
fn bug6_codex_output_text_done_flushes_trailing_underscore_prefix() {
    let vault = Vault::with_seed(4);
    let ev1 = json!({
        "type": "response.output_text.delta",
        "output_index": 0,
        "delta": "def __"
    });
    let ev2 = json!({
        "type": "response.output_text.done",
        "output_index": 0,
        "text": "def __"
    });

    let sse = format!(
        "event: response.output_text.delta\ndata: {ev1}\n\n\
event: response.output_text.done\ndata: {ev2}\n\n"
    );

    let mut r = StreamRehydrator::new("req-codex-underscore");
    let mut out = r.push_chunk(sse.as_bytes(), &vault);
    out.extend_from_slice(&r.finish(&vault));
    let out_str = String::from_utf8(out).unwrap();

    let mut streamed_text = String::new();
    for block in out_str.split("\n\n") {
        for line in block.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if v.get("type").and_then(Value::as_str) == Some("response.output_text.delta") {
                        streamed_text.push_str(v["delta"].as_str().unwrap_or(""));
                    }
                }
            }
        }
    }

    assert_eq!(streamed_text, "def __");
}

#[tokio::test]
async fn bug6_non_streaming_json_reply_is_rehydrated() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    let seen_upstream = Arc::new(Mutex::new(String::new()));
    let seen_bg = Arc::clone(&seen_upstream);

    tokio::spawn(async move {
        if let Ok((stream, _)) = listener.accept().await {
            let io = TokioIo::new(stream);
            let svc = service_fn(move |req: Request<Incoming>| {
                let seen_bg = Arc::clone(&seen_bg);
                async move {
                    let (_parts, mut body) = req.into_parts();
                    let mut bytes = Vec::new();
                    while let Some(frame) =
                        std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await
                    {
                        if let Ok(frame) = frame {
                            if let Ok(data) = frame.into_data() {
                                bytes.extend_from_slice(&data);
                            }
                        }
                    }
                    let req_str = String::from_utf8(bytes).unwrap();
                    *seen_bg.lock().unwrap() = req_str.clone();
                    let req_json: Value = serde_json::from_str(&req_str).unwrap();
                    let scrubbed_val = req_json["messages"][0]["content"].as_str().unwrap();

                    let reply = json!({
                        "content": [{ "type": "text", "text": format!("Echo: {scrubbed_val}") }]
                    })
                    .to_string();

                    Ok::<_, std::convert::Infallible>(
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(CONTENT_TYPE, "application/json")
                            .header(CONTENT_LENGTH, reply.len().to_string())
                            .body(ProxyBody::from_vec(reply.into_bytes()))
                            .unwrap(),
                    )
                }
            });
            let _ = http1::Builder::new().serve_connection(io, svc).await;
        }
    });

    let cfg = Config {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        anthropic_upstream: format!("http://{upstream_addr}"),
        openai_upstream: format!("http://{upstream_addr}"),
        gemini_upstream: format!("http://{upstream_addr}"),
        ner_model: None,
        ..Config::default()
    };
    let (proxy_addr, _handle) = start_proxy(cfg).await.unwrap();

    let payload = json!({
        "messages": [{ "role": "user", "content": "dev@example.test" }]
    })
    .to_string();

    let tcp = TcpStream::connect(proxy_addr).await.unwrap();
    let io = TokioIo::new(tcp);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/messages")
        .header(HOST, proxy_addr.to_string())
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, payload.len().to_string())
        .body(ProxyBody::from_vec(payload.into_bytes()))
        .unwrap();

    let resp = sender.send_request(req).await.unwrap();
    let mut body = resp.into_body();
    let mut out = Vec::new();
    while let Some(frame) = std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await {
        if let Ok(frame) = frame {
            if let Ok(data) = frame.into_data() {
                out.extend_from_slice(&data);
            }
        }
    }
    let reply_str = String::from_utf8(out).unwrap();
    assert!(!seen_upstream.lock().unwrap().contains("dev@example.test"));
    assert!(reply_str.contains("Echo: dev@example.test"));
    assert!(!reply_str.contains("__PHI_"));
}
