use std::net::SocketAddr;

use blindghost::config::Config;
use blindghost::proxy::start_proxy;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

async fn send_http(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).await.unwrap();
    let (head, resp_body) = resp.split_once("\r\n\r\n").unwrap();
    let status = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u16>()
        .unwrap();
    (status, resp_body.to_string())
}

async fn start_echo_upstream() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = vec![0u8; 8192];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let body = req.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            });
        }
    });
    addr
}

#[tokio::test]
async fn unified_daemon_isolates_session_vaults_and_controls() {
    let upstream = start_echo_upstream().await;
    let cfg = Config {
        anthropic_upstream: format!("http://{upstream}"),
        openai_upstream: format!("http://{upstream}"),
        gemini_upstream: format!("http://{upstream}"),
        ..Config::default()
    };
    let (proxy, handle) = start_proxy(cfg).await.unwrap();

    // Register two independent sessions.
    let (st1, b1) = send_http(proxy, "POST", "/__blindghost/api/sessions", r#"{"label":"claude"}"#).await;
    assert_eq!(st1, 201);
    let s1: Value = serde_json::from_str(&b1).unwrap();
    let id1 = s1["id"].as_str().unwrap().to_string();

    let (st2, b2) = send_http(proxy, "POST", "/__blindghost/api/sessions", r#"{"label":"codex"}"#).await;
    assert_eq!(st2, 201);
    let s2: Value = serde_json::from_str(&b2).unwrap();
    let id2 = s2["id"].as_str().unwrap().to_string();
    assert_ne!(id1, id2);

    // Send a secret through session 1.
    let msg = r#"{"messages":[{"role":"user","content":"call 817-926-8352"}]}"#;
    let (st, _) = send_http(proxy, "POST", &format!("/s/{id1}/v1/messages"), msg).await;
    assert_eq!(st, 200);

    // Session 1 has 1 replacement; session 2 still has 0.
    let (_, st1_body) = send_http(proxy, "GET", &format!("/__blindghost/api/status?session={id1}"), "").await;
    let st1_json: Value = serde_json::from_str(&st1_body).unwrap();
    assert_eq!(st1_json["total_replacements"], 1);
    assert_eq!(st1_json["vault_entries"], 1);

    let (_, st2_body) = send_http(proxy, "GET", &format!("/__blindghost/api/status?session={id2}"), "").await;
    let st2_json: Value = serde_json::from_str(&st2_body).unwrap();
    assert_eq!(st2_json["total_replacements"], 0);
    assert_eq!(st2_json["vault_entries"], 0);
    assert_eq!(st2_json["sessions"].as_array().unwrap().len(), 2);

    // Toggling passthrough on session 1 does not affect session 2.
    send_http(
        proxy,
        "POST",
        "/__blindghost/api/passthrough",
        &format!(r#"{{"passthrough":true,"session":"{id1}"}}"#),
    )
    .await;
    let (_, st2_after) = send_http(proxy, "GET", &format!("/__blindghost/api/status?session={id2}"), "").await;
    let st2_after_json: Value = serde_json::from_str(&st2_after).unwrap();
    assert_eq!(st2_after_json["passthrough"], false);

    // Deleting session 1 wipes it immediately; requests to it fail closed (404).
    let (del_st, _) = send_http(proxy, "DELETE", &format!("/__blindghost/api/sessions/{id1}"), "").await;
    assert_eq!(del_st, 200);
    let (gone_st, gone_body) = send_http(proxy, "POST", &format!("/s/{id1}/v1/messages"), msg).await;
    assert_eq!(gone_st, 404);
    assert!(gone_body.contains("blindghost_unknown_session"));

    // Session 2 still works normally.
    let (ok2, _) = send_http(proxy, "POST", &format!("/s/{id2}/v1/responses"), msg).await;
    assert_eq!(ok2, 200);

    handle.abort();
}
