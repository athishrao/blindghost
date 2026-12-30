//! Local HTTP forward proxy powered by `tokio` + `hyper`.
//!
//! Routes Anthropic (`ANTHROPIC_BASE_URL`) and OpenAI-compatible requests to
//! their configured upstreams, strips `Accept-Encoding` and stale
//! `Content-Length`, and scrubs sensitive PHI/PII/secrets in outbound JSON.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use hyper::body::{Body, Bytes, Frame, Incoming, SizeHint};
use hyper::header::{HeaderValue, ACCEPT_ENCODING, CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, HOST};
use hyper::server::conn::http1 as server_http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode, Uri};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use thiserror::Error;
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

use crate::config::Config;
use crate::detect::Detector;
use crate::scrub::scrub_json_payload;
use crate::sse::StreamRehydrator;
use crate::vault::Vault;

#[derive(Debug, Error)]
pub enum ProxyError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid upstream URL '{0}'")]
    InvalidUpstream(String),
    #[error("upstream HTTPS transport requires a root cert store (not yet wired in Checkpoint 3)")]
    HttpsRootStoreMissing,
    #[error("hyper error: {0}")]
    Hyper(#[from] hyper::Error),
    #[error("HTTP error: {0}")]
    Http(#[from] hyper::http::Error),
}

/// Shared proxy state scoped to a single CLI session.
pub struct ProxyState {
    pub config: Config,
    pub detector: Detector,
    pub vault: Mutex<Vault>,
}

impl ProxyState {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            detector: Detector::new(),
            vault: Mutex::new(Vault::new()),
        }
    }
}

/// Minimal full-buffer body implementing `hyper::body::Body` with zero extra crates.
#[derive(Debug, Clone)]
pub struct FullBytesBody {
    data: Option<Bytes>,
}

impl FullBytesBody {
    pub fn new(bytes: Bytes) -> Self {
        if bytes.is_empty() {
            Self { data: None }
        } else {
            Self { data: Some(bytes) }
        }
    }

    pub fn from_vec(vec: Vec<u8>) -> Self {
        Self::new(Bytes::from(vec))
    }

    pub fn empty() -> Self {
        Self { data: None }
    }
}

impl Body for FullBytesBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Poll::Ready(self.data.take().map(|b| Ok(Frame::data(b))))
    }

    fn is_end_stream(&self) -> bool {
        self.data.is_none()
    }

    fn size_hint(&self) -> SizeHint {
        let len = self.data.as_ref().map(|b| b.len() as u64).unwrap_or(0);
        SizeHint::with_exact(len)
    }
}

/// Starts the local proxy listener on `config.bind_addr` and returns the bound
/// address along with the background server task handle.
pub async fn start_proxy(config: Config) -> Result<(SocketAddr, JoinHandle<()>), ProxyError> {
    let listener = TcpListener::bind(config.bind_addr).await?;
    let local_addr = listener.local_addr()?;
    let state = Arc::new(ProxyState::new(config));

    let handle = tokio::spawn(async move {
        loop {
            let Ok((stream, _peer)) = listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            let state = Arc::clone(&state);

            tokio::spawn(async move {
                let svc = service_fn(move |req| {
                    let state = Arc::clone(&state);
                    async move { handle_request(req, state).await }
                });
                let _ = server_http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    Ok((local_addr, handle))
}

async fn handle_request(
    req: Request<Incoming>,
    state: Arc<ProxyState>,
) -> Result<Response<FullBytesBody>, Infallible> {
    match forward_request(req, state).await {
        Ok(resp) => Ok(resp),
        Err(err) => {
            let body = serde_json::json!({
                "error": "blindfold_proxy_error",
                "message": err.to_string(),
            })
            .to_string();
            let resp = Response::builder()
                .status(StatusCode::BAD_GATEWAY)
                .header(CONTENT_TYPE, "application/json")
                .header(CONTENT_LENGTH, body.len().to_string())
                .body(FullBytesBody::from_vec(body.into_bytes()))
                .unwrap();
            Ok(resp)
        }
    }
}

/// Resolves `(upstream_base_url, forwarded_path_and_query)` for an incoming request.
pub fn resolve_upstream<'a>(config: &'a Config, path_and_query: &'a str) -> (&'a str, &'a str) {
    if let Some(rest) = path_and_query.strip_prefix("/anthropic") {
        let forwarded = if rest.is_empty() { "/" } else { rest };
        (&config.anthropic_upstream, forwarded)
    } else if let Some(rest) = path_and_query.strip_prefix("/openai") {
        let forwarded = if rest.is_empty() { "/" } else { rest };
        (&config.openai_upstream, forwarded)
    } else if path_and_query.starts_with("/v1/chat/completions")
        || path_and_query.starts_with("/v1/responses")
    {
        (&config.openai_upstream, path_and_query)
    } else {
        (&config.anthropic_upstream, path_and_query)
    }
}

async fn collect_body(mut body: Incoming) -> Result<Vec<u8>, hyper::Error> {
    use hyper::body::Body as _;
    let mut out = Vec::new();
    while let Some(frame) = std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await {
        let frame = frame?;
        if let Ok(data) = frame.into_data() {
            out.extend_from_slice(&data);
        }
    }
    Ok(out)
}

async fn forward_request(
    req: Request<Incoming>,
    state: Arc<ProxyState>,
) -> Result<Response<FullBytesBody>, ProxyError> {
    let (parts, incoming_body) = req.into_parts();
    let path_and_query = parts
        .uri
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/");

    let (upstream_base, forwarded_path) = resolve_upstream(&state.config, path_and_query);
    let upstream_uri: Uri = upstream_base
        .parse()
        .map_err(|_| ProxyError::InvalidUpstream(upstream_base.to_string()))?;

    let scheme = upstream_uri.scheme_str().unwrap_or("http");
    if scheme != "http" {
        return Err(ProxyError::HttpsRootStoreMissing);
    }

    let authority = upstream_uri
        .authority()
        .ok_or_else(|| ProxyError::InvalidUpstream(upstream_base.to_string()))?;
    let host = authority.host();
    let port = authority.port_u16().unwrap_or(80);
    let upstream_addr = format!("{host}:{port}");

    let is_json = parts
        .headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_ascii_lowercase().contains("application/json"))
        .unwrap_or(false);

    let mut body_bytes = collect_body(incoming_body).await?;
    let mut modified = false;

    if is_json && !body_bytes.is_empty() {
        if let Ok(mut json) = serde_json::from_slice::<Value>(&body_bytes) {
            let report = {
                let mut vault = state.vault.lock().expect("vault mutex poisoned");
                scrub_json_payload(&mut json, &state.detector, &mut vault)
            };
            if !report.is_empty() {
                if let Ok(serialized) = serde_json::to_vec(&json) {
                    body_bytes = serialized;
                    modified = true;
                }
            }
        }
    }

    // Build outbound request with sanitized headers.
    let mut out_req_builder = Request::builder()
        .method(parts.method)
        .uri(forwarded_path);

    for (name, value) in &parts.headers {
        if name == ACCEPT_ENCODING || name == HOST || name == CONNECTION {
            continue;
        }
        if modified && name == CONTENT_LENGTH {
            // Drop stale Content-Length on modified payloads.
            continue;
        }
        out_req_builder = out_req_builder.header(name, value);
    }

    out_req_builder = out_req_builder.header(HOST, HeaderValue::from_str(authority.as_str()).map_err(|_| ProxyError::InvalidUpstream(upstream_base.to_string()))?);
    if modified {
        out_req_builder = out_req_builder.header(CONTENT_LENGTH, body_bytes.len().to_string());
    }

    let out_req = out_req_builder.body(FullBytesBody::from_vec(body_bytes))?;

    let tcp = TcpStream::connect(&upstream_addr).await?;
    let io = TokioIo::new(tcp);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await?;
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let upstream_resp = sender.send_request(out_req).await?;
    let (resp_parts, resp_body) = upstream_resp.into_parts();
    let mut resp_bytes = collect_body(resp_body).await?;

    let is_sse = resp_parts
        .headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_ascii_lowercase().contains("text/event-stream"))
        .unwrap_or(false);

    if is_sse && !resp_bytes.is_empty() {
        let mut rehydrator = StreamRehydrator::new("req");
        let vault = state.vault.lock().expect("vault mutex poisoned");
        let mut rehydrated = rehydrator.push_chunk(&resp_bytes, &vault);
        rehydrated.extend_from_slice(&rehydrator.finish(&vault));
        resp_bytes = rehydrated;
    }

    let mut resp_builder = Response::builder().status(resp_parts.status);
    for (name, value) in &resp_parts.headers {
        if name == CONNECTION {
            continue;
        }
        if is_sse && name == CONTENT_LENGTH {
            continue;
        }
        resp_builder = resp_builder.header(name, value);
    }
    if is_sse {
        resp_builder = resp_builder.header(CONTENT_LENGTH, resp_bytes.len().to_string());
    }

    Ok(resp_builder.body(FullBytesBody::from_vec(resp_bytes))?)
}
