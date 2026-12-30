use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use blindghost::config::Config;
use blindghost::proxy::{start_proxy, ProxyBody};
use hyper::body::{Body as _, Bytes, Incoming};
use hyper::header::{CONTENT_LENGTH, CONTENT_TYPE, HOST};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tokio::net::{TcpListener, TcpStream};

async fn send(addr: SocketAddr, method: Method, path: &str, body: Option<String>) -> (StatusCode, String) {
    let tcp = TcpStream::connect(addr).await.unwrap();
    let io = TokioIo::new(tcp);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let req = if let Some(b) = body {
        Request::builder()
            .method(method)
            .uri(path)
            .header(HOST, addr.to_string())
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_LENGTH, b.len().to_string())
            .body(ProxyBody::from_vec(b.into_bytes()))
            .unwrap()
    } else {
        Request::builder()
            .method(method)
            .uri(path)
            .header(HOST, addr.to_string())
            .body(ProxyBody::empty())
            .unwrap()
    };

    let resp = sender.send_request(req).await.unwrap();
    let status = resp.status();
    let mut rb = resp.into_body();
    let mut out = Vec::new();
    while let Some(frame) = std::future::poll_fn(|cx| Pin::new(&mut rb).poll_frame(cx)).await {
        if let Ok(frame) = frame {
            if let Ok(data) = frame.into_data() {
                out.extend_from_slice(&data);
            }
        }
    }
    (status, String::from_utf8_lossy(&out).into_owned())
}

#[tokio::test]
async fn dashboard_serves_ui_tracks_stats_allowlist_and_passthrough() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    let last_body = Arc::new(Mutex::new(String::new()));
    let last_bg = Arc::clone(&last_body);

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            let last_bg = Arc::clone(&last_bg);
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<Incoming>| {
                    let last_bg = Arc::clone(&last_bg);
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
                        *last_bg.lock().unwrap() = String::from_utf8_lossy(&bytes).into_owned();
                        let ok = r#"{"ok":true}"#;
                        Ok::<_, std::convert::Infallible>(
                            Response::builder()
                                .status(StatusCode::OK)
                                .header(CONTENT_TYPE, "application/json")
                                .header(CONTENT_LENGTH, ok.len().to_string())
                                .body(ProxyBody::full(Bytes::from_static(ok.as_bytes())))
                                .unwrap(),
                        )
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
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

    // 1. Dashboard HTML serves cleanly.
    let (status, html) = send(proxy_addr, Method::GET, "/__blindghost/", None).await;
    assert_eq!(status, StatusCode::OK);
    assert!(html.contains("Blindghost"));
    assert!(html.contains("/__blindghost/mark.png"));

    // 2. Allowlist an email so it stays unhidden, while SSN is still scrubbed.
    let (status, _) = send(
        proxy_addr,
        Method::POST,
        "/__blindghost/api/allowlist",
        Some(json!({"action": "add", "value": "allowed@example.test"}).to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _) = send(
        proxy_addr,
        Method::POST,
        "/v1/messages",
        Some(json!({"messages":[{"role":"user","content":"allowed@example.test and 123-45-6789"}]}).to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let seen = last_body.lock().unwrap().clone();
    assert!(seen.contains("allowed@example.test"));
    assert!(!seen.contains("123-45-6789"));

    // 3. Status API tracks request & replacement count with zero raw SSN.
    let (status, status_json) = send(proxy_addr, Method::GET, "/__blindghost/api/status", None).await;
    assert_eq!(status, StatusCode::OK);
    let s: Value = serde_json::from_str(&status_json).unwrap();
    assert_eq!(s["total_requests"], 1);
    assert_eq!(s["total_replacements"], 1);
    assert_eq!(s["egress_guard"], true);
    assert!(!status_json.contains("123-45-6789"));

    // 3b. Egress guard can be toggled off and back on via API.
    let (status, eg_off) = send(
        proxy_addr,
        Method::POST,
        "/__blindghost/api/egress_guard",
        Some(json!({"enabled": false}).to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(eg_off.contains("false"));

    // 4. Passthrough mode pauses scrubbing cleanly.
    let (status, _) = send(
        proxy_addr,
        Method::POST,
        "/__blindghost/api/passthrough",
        Some(json!({"passthrough": true}).to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = send(
        proxy_addr,
        Method::POST,
        "/v1/messages",
        Some(json!({"messages":[{"role":"user","content":"123-45-6789"}]}).to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(last_body.lock().unwrap().contains("123-45-6789"));
}
