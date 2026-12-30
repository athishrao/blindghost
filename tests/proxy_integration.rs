use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use blindghost::config::Config;
use blindghost::proxy::{start_proxy, ProxyBody};
use hyper::body::{Body as _, Bytes, Incoming};
use hyper::header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, HOST};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use tokio::net::{TcpListener, TcpStream};

#[derive(Debug, Clone)]
struct CapturedRequest {
    method: Method,
    path: String,
    had_accept_encoding: bool,
    content_length: Option<usize>,
    body: String,
}

async fn start_mock_upstream() -> (SocketAddr, Arc<Mutex<Vec<CapturedRequest>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let captured = Arc::new(Mutex::new(Vec::new()));
    let captured_bg = Arc::clone(&captured);

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            let captured = Arc::clone(&captured_bg);

            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<Incoming>| {
                    let captured = Arc::clone(&captured);
                    async move {
                        let (parts, mut body) = req.into_parts();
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

                        let had_accept_encoding = parts.headers.contains_key(ACCEPT_ENCODING);
                        let content_length = parts
                            .headers
                            .get(CONTENT_LENGTH)
                            .and_then(|v| v.to_str().ok())
                            .and_then(|s| s.parse::<usize>().ok());

                        captured.lock().unwrap().push(CapturedRequest {
                            method: parts.method,
                            path: parts.uri.to_string(),
                            had_accept_encoding,
                            content_length,
                            body: String::from_utf8_lossy(&bytes).into_owned(),
                        });

                        let resp_body = r#"{"ok":true}"#;
                        Ok::<_, std::convert::Infallible>(
                            Response::builder()
                                .status(StatusCode::OK)
                                .header(CONTENT_TYPE, "application/json")
                                .header(CONTENT_LENGTH, resp_body.len().to_string())
                                .body(ProxyBody::full(Bytes::from_static(resp_body.as_bytes())))
                                .unwrap(),
                        )
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    (addr, captured)
}

async fn send_request(
    addr: SocketAddr,
    req: Request<ProxyBody>,
) -> (StatusCode, String) {
    let tcp = TcpStream::connect(addr).await.unwrap();
    let io = TokioIo::new(tcp);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let resp = sender.send_request(req).await.unwrap();
    let status = resp.status();
    let mut resp_body = resp.into_body();
    let mut out = Vec::new();
    while let Some(frame) =
        std::future::poll_fn(|cx| Pin::new(&mut resp_body).poll_frame(cx)).await
    {
        if let Ok(frame) = frame {
            if let Ok(data) = frame.into_data() {
                out.extend_from_slice(&data);
            }
        }
    }
    (status, String::from_utf8(out).unwrap())
}

#[tokio::test]
async fn proxy_scrubs_anthropic_and_openai_requests_and_fixes_headers() {
    let (upstream_addr, captured) = start_mock_upstream().await;
    let upstream_url = format!("http://{upstream_addr}");

    let cfg = Config {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        anthropic_upstream: upstream_url.clone(),
        openai_upstream: upstream_url.clone(),
        gemini_upstream: upstream_url,
        ner_model: None,
        ..Config::default()
    };

    let (proxy_addr, _handle) = start_proxy(cfg).await.unwrap();

    // 1. Anthropic request
    let anthropic_body = include_str!("../fixtures/anthropic_request.json");
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/messages")
        .header(HOST, proxy_addr.to_string())
        .header(CONTENT_TYPE, "application/json")
        .header(ACCEPT_ENCODING, "gzip, br")
        .header(CONTENT_LENGTH, anthropic_body.len().to_string())
        .body(ProxyBody::from_vec(anthropic_body.as_bytes().to_vec()))
        .unwrap();
    let (status, resp) = send_request(proxy_addr, req).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp, r#"{"ok":true}"#);

    // 2. OpenAI request
    let openai_body = include_str!("../fixtures/openai_request.json");
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses")
        .header(HOST, proxy_addr.to_string())
        .header(CONTENT_TYPE, "application/json")
        .header(ACCEPT_ENCODING, "gzip")
        .header(CONTENT_LENGTH, openai_body.len().to_string())
        .body(ProxyBody::from_vec(openai_body.as_bytes().to_vec()))
        .unwrap();
    let (status, _) = send_request(proxy_addr, req).await;
    assert_eq!(status, StatusCode::OK);

    // 3. Empty-body GET passes through untouched.
    let req = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .header(HOST, proxy_addr.to_string())
        .body(ProxyBody::empty())
        .unwrap();
    let (status, _) = send_request(proxy_addr, req).await;
    assert_eq!(status, StatusCode::OK);

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 3);

    let a_req = &reqs[0];
    assert_eq!(a_req.path, "/v1/messages");
    assert!(!a_req.had_accept_encoding);
    assert_eq!(a_req.content_length, Some(a_req.body.len()));
    assert!(!a_req.body.contains("123-45-6789"));
    assert!(!a_req.body.contains("AKIAIOSFODNN7EXAMPLE"));
    assert!(a_req.body.contains("__PHI_"));

    let o_req = &reqs[1];
    assert_eq!(o_req.path, "/v1/responses");
    assert!(!o_req.had_accept_encoding);
    assert!(!o_req.body.contains("ops.team@example-fintech.test"));
    assert!(o_req.body.contains("__PHI_"));

    assert_eq!(reqs[2].method, Method::GET);
    assert_eq!(reqs[2].path, "/v1/models");
}

#[tokio::test]
async fn proxy_fails_closed_on_compressed_non_json_and_invalid_json_bodies() {
    let (upstream_addr, captured) = start_mock_upstream().await;
    let upstream_url = format!("http://{upstream_addr}");

    let cfg = Config {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        anthropic_upstream: upstream_url.clone(),
        openai_upstream: upstream_url.clone(),
        gemini_upstream: upstream_url,
        ner_model: None,
        ..Config::default()
    };
    let (proxy_addr, _handle) = start_proxy(cfg).await.unwrap();

    // Compressed body -> 415
    let body = "fake-gzip-bytes";
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/messages")
        .header(HOST, proxy_addr.to_string())
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_ENCODING, "gzip")
        .header(CONTENT_LENGTH, body.len().to_string())
        .body(ProxyBody::from_vec(body.as_bytes().to_vec()))
        .unwrap();
    let (status, _) = send_request(proxy_addr, req).await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);

    // Non-JSON body -> 415
    let body = "DB_PASSWORD=should_not_leak";
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/messages")
        .header(HOST, proxy_addr.to_string())
        .header(CONTENT_TYPE, "text/plain")
        .header(CONTENT_LENGTH, body.len().to_string())
        .body(ProxyBody::from_vec(body.as_bytes().to_vec()))
        .unwrap();
    let (status, _) = send_request(proxy_addr, req).await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);

    // Malformed JSON -> 400
    let body = "{not-valid-json";
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/messages")
        .header(HOST, proxy_addr.to_string())
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, body.len().to_string())
        .body(ProxyBody::from_vec(body.as_bytes().to_vec()))
        .unwrap();
    let (status, _) = send_request(proxy_addr, req).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // None of the blocked requests may have reached the upstream.
    assert!(captured.lock().unwrap().is_empty());
}
