//! Local HTTP/HTTPS forward proxy powered by `tokio` + `hyper` + `rustls`.
//!
//! - Supports real HTTPS upstreams via `tokio-rustls` + `webpki-roots`.
//! - Streams SSE responses live through `StreamRehydrator` chunk by chunk.
//! - Fails closed: blocks non-empty compressed, non-JSON, or unparseable
//!   request bodies instead of forwarding them unscanned.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Instant;

use hyper::body::{Body, Bytes, Frame, Incoming, SizeHint};
use hyper::header::{
    HeaderValue, ACCEPT_ENCODING, CONNECTION, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, HOST,
};
use hyper::server::conn::http1 as server_http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode, Uri};
use hyper_util::rt::TokioIo;
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, RootCertStore};
use serde_json::Value;
use thiserror::Error;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_rustls::TlsConnector;

use crate::config::Config;
use crate::dashboard::{
    handle_dashboard_static, is_dashboard_path, json_response, SessionStats,
};
use crate::detect::ner::{load_ner_backend_with_mode, NerError, NerMode};
use crate::detect::Detector;
use crate::model::inspect_local_models;
use crate::scrub::{scrub_json_payload_with_allowlist, ScrubReport};
use crate::sse::StreamRehydrator;
use crate::vault::Vault;

#[derive(Debug, Error)]
pub enum ProxyError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid upstream URL '{0}'")]
    InvalidUpstream(String),
    #[error("invalid TLS server name '{0}'")]
    InvalidServerName(String),
    #[error("NER model error: {0}")]
    Ner(#[from] NerError),
    #[error("blocked compressed request body (Content-Encoding: {0})")]
    CompressedRequestBlocked(String),
    #[error("blocked non-JSON request body (Content-Type: {0})")]
    NonJsonRequestBlocked(String),
    #[error("blocked unparseable JSON request body")]
    InvalidJsonRequestBlocked,
    #[error("hyper error: {0}")]
    Hyper(#[from] hyper::Error),
    #[error("HTTP error: {0}")]
    Http(#[from] hyper::http::Error),
}

impl ProxyError {
    fn status_code(&self) -> StatusCode {
        match self {
            ProxyError::CompressedRequestBlocked(_) | ProxyError::NonJsonRequestBlocked(_) => {
                StatusCode::UNSUPPORTED_MEDIA_TYPE
            }
            ProxyError::InvalidJsonRequestBlocked => StatusCode::BAD_REQUEST,
            _ => StatusCode::BAD_GATEWAY,
        }
    }
}

/// Shared proxy state scoped to a single CLI session.
pub struct ProxyState {
    pub config: Config,
    pub detector_regex: Detector,
    pub detector_ner: Option<Detector>,
    pub ner_mode_loaded: Option<NerMode>,
    pub ner_enabled: AtomicBool,
    pub ner_cached_mode: Option<&'static str>,
    pub vault: Arc<Mutex<Vault>>,
    pub stats: Mutex<SessionStats>,
    pub allowlist: Mutex<Vec<String>>,
    pub passthrough: AtomicBool,
    pub egress_guard: AtomicBool,
    pub tls_connector: TlsConnector,
    pub next_request_id: AtomicU64,
}

impl ProxyState {
    pub fn new(config: Config) -> Result<Self, ProxyError> {
        let detector_regex = Detector::new();
        let (detector_ner, ner_mode_loaded) = if let Some(dir) = &config.ner_model {
            let (backend, resolved) = load_ner_backend_with_mode(dir, config.ner_mode)?;
            let mode_name = match resolved {
                NerMode::Blink => "blink (CoreML ANE)",
                NerMode::Standard => "onnx (CPU)",
            };
            tracing::info!("loaded NER model from '{}' using {mode_name}", dir.display());
            (Some(Detector::new().with_ner(Arc::from(backend))), Some(resolved))
        } else {
            (None, None)
        };
        let ner_enabled = AtomicBool::new(ner_mode_loaded.is_some());
        let local_models = inspect_local_models();
        let ner_cached_mode = if local_models.blink_ready && local_models.has_ane {
            Some("blink")
        } else if local_models.onnx_ready {
            Some("onnx")
        } else {
            None
        };

        let mut root_store = RootCertStore::empty();
        root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let tls_config = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .expect("ring TLS provider supports default protocol versions")
            .with_root_certificates(root_store)
            .with_no_client_auth();

        Ok(Self {
            config,
            detector_regex,
            detector_ner,
            ner_mode_loaded,
            ner_enabled,
            ner_cached_mode,
            vault: Arc::new(Mutex::new(Vault::new())),
            stats: Mutex::new(SessionStats::default()),
            allowlist: Mutex::new(Vec::new()),
            passthrough: AtomicBool::new(false),
            egress_guard: AtomicBool::new(true),
            tls_connector: TlsConnector::from(Arc::new(tls_config)),
            next_request_id: AtomicU64::new(1),
        })
    }

    pub fn active_detector(&self) -> &Detector {
        if self.ner_enabled.load(Ordering::Relaxed) {
            self.detector_ner.as_ref().unwrap_or(&self.detector_regex)
        } else {
            &self.detector_regex
        }
    }

    pub fn detector_status(&self) -> (&'static str, Vec<&'static str>) {
        let mut available = vec!["regex"];
        let active = match self.ner_mode_loaded {
            Some(NerMode::Blink) => {
                available.push("blink");
                if self.ner_enabled.load(Ordering::Relaxed) {
                    "blink"
                } else {
                    "regex"
                }
            }
            Some(NerMode::Standard) => {
                available.push("onnx");
                if self.ner_enabled.load(Ordering::Relaxed) {
                    "onnx"
                } else {
                    "regex"
                }
            }
            None => "regex",
        };
        (active, available)
    }

    fn next_req_id(&self) -> String {
        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        format!("req-{id}")
    }
}

/// Body type supporting both exact buffered responses and live streaming SSE.
pub enum ProxyBody {
    Full(Option<Bytes>),
    Stream(mpsc::Receiver<Result<Frame<Bytes>, Infallible>>),
}

impl ProxyBody {
    pub fn full(bytes: Bytes) -> Self {
        if bytes.is_empty() {
            Self::Full(None)
        } else {
            Self::Full(Some(bytes))
        }
    }

    pub fn from_vec(vec: Vec<u8>) -> Self {
        Self::full(Bytes::from(vec))
    }

    pub fn empty() -> Self {
        Self::Full(None)
    }

    pub fn stream(rx: mpsc::Receiver<Result<Frame<Bytes>, Infallible>>) -> Self {
        Self::Stream(rx)
    }
}

impl Body for ProxyBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.get_mut() {
            ProxyBody::Full(opt) => Poll::Ready(opt.take().map(|b| Ok(Frame::data(b)))),
            ProxyBody::Stream(rx) => rx.poll_recv(cx),
        }
    }

    fn is_end_stream(&self) -> bool {
        match self {
            ProxyBody::Full(opt) => opt.is_none(),
            ProxyBody::Stream(_) => false,
        }
    }

    fn size_hint(&self) -> SizeHint {
        match self {
            ProxyBody::Full(opt) => {
                let len = opt.as_ref().map(|b| b.len() as u64).unwrap_or(0);
                SizeHint::with_exact(len)
            }
            ProxyBody::Stream(_) => SizeHint::default(),
        }
    }
}

/// Starts the local proxy listener on `config.bind_addr` and returns the bound
/// address along with the background server task handle.
pub async fn start_proxy(config: Config) -> Result<(SocketAddr, JoinHandle<()>), ProxyError> {
    let listener = TcpListener::bind(config.bind_addr).await?;
    let local_addr = listener.local_addr()?;
    let state = Arc::new(ProxyState::new(config)?);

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

/// The dashboard API can switch protection off and lists allowlisted values, so
/// other websites must not reach it. A `Host` that is a domain name other than
/// `localhost` is refused (DNS rebinding), as is any `Origin` other than the
/// dashboard's own (cross-site requests).
fn is_trusted_dashboard_request(headers: &hyper::HeaderMap) -> bool {
    let Some(host) = headers.get(HOST).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let is_local_name = host
        .parse::<hyper::http::uri::Authority>()
        .map(|authority| {
            let name = authority.host().trim_start_matches('[').trim_end_matches(']');
            name.eq_ignore_ascii_case("localhost") || name.parse::<std::net::IpAddr>().is_ok()
        })
        .unwrap_or(false);
    let is_same_origin = headers.get(hyper::header::ORIGIN).map_or(true, |origin| {
        origin.to_str().ok() == Some(format!("http://{host}").as_str())
    });
    is_local_name && is_same_origin
}

async fn handle_dashboard(
    req: Request<Incoming>,
    state: Arc<ProxyState>,
) -> Response<ProxyBody> {
    let path = req.uri().path().to_string();
    let method = req.method().clone();

    if !is_trusted_dashboard_request(req.headers()) {
        return json_response(
            StatusCode::FORBIDDEN,
            serde_json::json!({ "error": "dashboard is only available from its own local address" }),
        );
    }

    if let Some(resp) = handle_dashboard_static(&method, &path) {
        return resp;
    }

    match (method, path.as_str()) {
        (hyper::Method::GET, "/__blindghost/api/status") => {
            let vault_len = state.vault.lock().expect("vault poisoned").len();
            let passthrough = state.passthrough.load(Ordering::Relaxed);
            let egress_guard = state.egress_guard.load(Ordering::Relaxed);
            let allowlist = state.allowlist.lock().expect("allowlist poisoned").clone();
            let (detector_mode, available_modes) = state.detector_status();
            let body = state.stats.lock().expect("stats poisoned").to_json(
                vault_len,
                passthrough,
                egress_guard,
                &allowlist,
                detector_mode,
                &available_modes,
                state.ner_cached_mode,
            );
            json_response(StatusCode::OK, body)
        }
        (hyper::Method::POST, "/__blindghost/api/detector") => {
            let bytes = collect_body(req.into_body()).await.unwrap_or_default();
            if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                if let Some(mode) = v.get("mode").and_then(Value::as_str) {
                    match mode {
                        "regex" => {
                            state.ner_enabled.store(false, Ordering::Relaxed);
                            let (cur, avail) = state.detector_status();
                            return json_response(
                                StatusCode::OK,
                                serde_json::json!({ "detector_mode": cur, "available_modes": avail }),
                            );
                        }
                        "blink" if state.ner_mode_loaded == Some(NerMode::Blink) => {
                            state.ner_enabled.store(true, Ordering::Relaxed);
                            let (cur, avail) = state.detector_status();
                            return json_response(
                                StatusCode::OK,
                                serde_json::json!({ "detector_mode": cur, "available_modes": avail }),
                            );
                        }
                        "onnx" if state.ner_mode_loaded == Some(NerMode::Standard) => {
                            state.ner_enabled.store(true, Ordering::Relaxed);
                            let (cur, avail) = state.detector_status();
                            return json_response(
                                StatusCode::OK,
                                serde_json::json!({ "detector_mode": cur, "available_modes": avail }),
                            );
                        }
                        "blink" | "onnx" => {
                            return json_response(
                                StatusCode::CONFLICT,
                                serde_json::json!({ "error": format!("mode '{mode}' is not loaded in this session") }),
                            );
                        }
                        _ => {}
                    }
                }
            }
            json_response(
                StatusCode::BAD_REQUEST,
                serde_json::json!({ "error": "expected {\"mode\": \"regex\" | \"blink\" | \"onnx\"}" }),
            )
        }
        (hyper::Method::POST, "/__blindghost/api/egress_guard") => {
            let bytes = collect_body(req.into_body()).await.unwrap_or_default();
            if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                if let Some(enabled) = v.get("enabled").and_then(Value::as_bool) {
                    state.egress_guard.store(enabled, Ordering::Relaxed);
                    return json_response(
                        StatusCode::OK,
                        serde_json::json!({ "egress_guard": enabled }),
                    );
                }
            }
            json_response(
                StatusCode::BAD_REQUEST,
                serde_json::json!({ "error": "expected {\"enabled\": bool}" }),
            )
        }
        (hyper::Method::POST, "/__blindghost/api/passthrough") => {
            let bytes = collect_body(req.into_body()).await.unwrap_or_default();
            if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                if let Some(pt) = v.get("passthrough").and_then(Value::as_bool) {
                    state.passthrough.store(pt, Ordering::Relaxed);
                    return json_response(
                        StatusCode::OK,
                        serde_json::json!({ "passthrough": pt }),
                    );
                }
            }
            json_response(
                StatusCode::BAD_REQUEST,
                serde_json::json!({ "error": "expected {\"passthrough\": bool}" }),
            )
        }
        (hyper::Method::POST, "/__blindghost/api/allowlist") => {
            let bytes = collect_body(req.into_body()).await.unwrap_or_default();
            if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                let action = v.get("action").and_then(Value::as_str).unwrap_or("");
                let value = v.get("value").and_then(Value::as_str).unwrap_or("").trim();
                let mut list = state.allowlist.lock().expect("allowlist poisoned");
                match action {
                    "add" if !value.is_empty() => {
                        if !list.iter().any(|x| x == value) {
                            list.push(value.to_string());
                        }
                    }
                    "remove" => {
                        list.retain(|x| x != value);
                    }
                    _ => {}
                }
                return json_response(
                    StatusCode::OK,
                    serde_json::json!({ "allowlist": list.clone() }),
                );
            }
            json_response(
                StatusCode::BAD_REQUEST,
                serde_json::json!({ "error": "expected {\"action\":\"add|remove\",\"value\":\"...\"}" }),
            )
        }
        _ => json_response(
            StatusCode::NOT_FOUND,
            serde_json::json!({ "error": "not found" }),
        ),
    }
}

async fn handle_request(
    req: Request<Incoming>,
    state: Arc<ProxyState>,
) -> Result<Response<ProxyBody>, Infallible> {
    if is_dashboard_path(req.uri().path()) {
        return Ok(handle_dashboard(req, state).await);
    }

    match forward_request(req, state).await {
        Ok(resp) => Ok(resp),
        Err(err) => {
            let status = err.status_code();
            let body = serde_json::json!({
                "error": "blindghost_proxy_error",
                "message": err.to_string(),
            })
            .to_string();
            let resp = Response::builder()
                .status(status)
                .header(CONTENT_TYPE, "application/json")
                .header(CONTENT_LENGTH, body.len().to_string())
                .body(ProxyBody::from_vec(body.into_bytes()))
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
    } else if let Some(rest) = path_and_query.strip_prefix("/gemini") {
        let forwarded = if rest.is_empty() { "/" } else { rest };
        (&config.gemini_upstream, forwarded)
    } else if path_and_query.starts_with("/v1beta/") || path_and_query.starts_with("/v1alpha/") {
        (&config.gemini_upstream, path_and_query)
    } else if path_and_query.starts_with("/v1/chat/completions")
        || path_and_query.starts_with("/v1/responses")
    {
        (&config.openai_upstream, path_and_query)
    } else if path_and_query.starts_with("/responses") {
        // Normalize bare `/responses` to `/v1/responses` for OpenAI/Codex.
        (&config.openai_upstream, "/v1/responses")
    } else {
        (&config.anthropic_upstream, path_and_query)
    }
}

async fn collect_body(mut body: Incoming) -> Result<Vec<u8>, hyper::Error> {
    let mut out = Vec::new();
    while let Some(frame) = std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await {
        let frame = frame?;
        if let Ok(data) = frame.into_data() {
            out.extend_from_slice(&data);
        }
    }
    Ok(out)
}

async fn send_upstream(
    state: &ProxyState,
    scheme: &str,
    host: &str,
    port: u16,
    req: Request<ProxyBody>,
) -> Result<Response<Incoming>, ProxyError> {
    let addr = format!("{host}:{port}");
    let tcp = TcpStream::connect(&addr).await?;

    if scheme == "https" {
        let server_name = ServerName::try_from(host.to_string())
            .map_err(|_| ProxyError::InvalidServerName(host.to_string()))?;
        let tls = state.tls_connector.connect(server_name, tcp).await?;
        let io = TokioIo::new(tls);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        Ok(sender.send_request(req).await?)
    } else {
        let io = TokioIo::new(tcp);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        Ok(sender.send_request(req).await?)
    }
}

async fn forward_request(
    req: Request<Incoming>,
    state: Arc<ProxyState>,
) -> Result<Response<ProxyBody>, ProxyError> {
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

    let scheme = upstream_uri.scheme_str().unwrap_or("https");
    let authority = upstream_uri
        .authority()
        .ok_or_else(|| ProxyError::InvalidUpstream(upstream_base.to_string()))?;
    let host = authority.host();
    let port = authority
        .port_u16()
        .unwrap_or_else(|| if scheme == "https" { 443 } else { 80 });

    let req_id = state.next_req_id();
    let provider_name = if upstream_base == state.config.gemini_upstream {
        "gemini"
    } else if upstream_base == state.config.openai_upstream {
        "openai"
    } else {
        "anthropic"
    };
    let mut body_bytes = collect_body(incoming_body).await?;
    let mut modified = false;
    let passthrough = state.passthrough.load(Ordering::Relaxed);
    let mut scrub_report = ScrubReport::default();
    let scrub_start = Instant::now();

    // Fail closed on any non-empty body we cannot inspect (unless passthrough is active).
    if !body_bytes.is_empty() && !passthrough {
        if let Some(enc) = parts.headers.get(CONTENT_ENCODING) {
            let val = enc.to_str().unwrap_or("<binary>").to_string();
            state
                .stats
                .lock()
                .expect("stats poisoned")
                .record_blocked(req_id, provider_name, forwarded_path, "compressed");
            return Err(ProxyError::CompressedRequestBlocked(val));
        }

        let content_type = parts
            .headers
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !content_type.to_ascii_lowercase().contains("application/json") {
            state
                .stats
                .lock()
                .expect("stats poisoned")
                .record_blocked(req_id, provider_name, forwarded_path, "non-json");
            return Err(ProxyError::NonJsonRequestBlocked(
                if content_type.is_empty() {
                    "<missing>".to_string()
                } else {
                    content_type.to_string()
                },
            ));
        }

        let mut json: Value = serde_json::from_slice(&body_bytes).map_err(|_| {
            state
                .stats
                .lock()
                .expect("stats poisoned")
                .record_blocked(req_id.clone(), provider_name, forwarded_path, "invalid-json");
            ProxyError::InvalidJsonRequestBlocked
        })?;

        let allowlist = state.allowlist.lock().expect("allowlist poisoned").clone();
        scrub_report = {
            let mut vault = state.vault.lock().expect("vault mutex poisoned");
            scrub_json_payload_with_allowlist(&mut json, state.active_detector(), &mut vault, &allowlist)
        };
        if !scrub_report.is_empty() {
            body_bytes =
                serde_json::to_vec(&json).map_err(|_| ProxyError::InvalidJsonRequestBlocked)?;
            modified = true;
        }
    }

    state.stats.lock().expect("stats poisoned").record_forwarded(
        req_id.clone(),
        provider_name,
        forwarded_path,
        &scrub_report.counts,
        scrub_report.total_replacements,
        scrub_start.elapsed().as_secs_f64() * 1000.0,
        passthrough,
    );

    // Build outbound request with sanitized headers.
    let mut out_req_builder = Request::builder().method(parts.method).uri(forwarded_path);

    for (name, value) in &parts.headers {
        if name == ACCEPT_ENCODING || name == HOST || name == CONNECTION {
            continue;
        }
        if modified && name == CONTENT_LENGTH {
            continue;
        }
        out_req_builder = out_req_builder.header(name, value);
    }

    let host_header = HeaderValue::from_str(authority.as_str())
        .map_err(|_| ProxyError::InvalidUpstream(upstream_base.to_string()))?;
    out_req_builder = out_req_builder.header(HOST, host_header);
    if modified {
        out_req_builder = out_req_builder.header(CONTENT_LENGTH, body_bytes.len().to_string());
    }

    let out_req = out_req_builder.body(ProxyBody::from_vec(body_bytes))?;
    let upstream_resp = send_upstream(&state, scheme, host, port, out_req).await?;
    let (resp_parts, mut resp_body) = upstream_resp.into_parts();

    let is_sse = resp_parts
        .headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_ascii_lowercase().contains("text/event-stream"))
        .unwrap_or(false);

    let is_json_resp = resp_parts
        .headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_ascii_lowercase().contains("application/json"))
        .unwrap_or(false);

    let mut resp_builder = Response::builder().status(resp_parts.status);
    for (name, value) in &resp_parts.headers {
        if name == CONNECTION {
            continue;
        }
        if (is_sse || is_json_resp) && name == CONTENT_LENGTH {
            // Rehydrated response length differs from upstream; omit stale header.
            continue;
        }
        resp_builder = resp_builder.header(name, value);
    }

    if is_sse {
        // Live streaming: rehydrate each incoming chunk immediately without buffering the whole reply.
        let (tx, rx) = mpsc::channel::<Result<Frame<Bytes>, Infallible>>(32);
        let vault_arc = Arc::clone(&state.vault);
        let egress_guard = state.egress_guard.load(Ordering::Relaxed);

        tokio::spawn(async move {
            let mut rehydrator = StreamRehydrator::with_egress_guard(req_id, egress_guard);
            while let Some(frame_res) =
                std::future::poll_fn(|cx| Pin::new(&mut resp_body).poll_frame(cx)).await
            {
                let Ok(frame) = frame_res else {
                    break;
                };
                if let Ok(data) = frame.into_data() {
                    let out = {
                        let vault = vault_arc.lock().expect("vault mutex poisoned");
                        rehydrator.push_chunk(&data, &vault)
                    };
                    if !out.is_empty() && tx.send(Ok(Frame::data(Bytes::from(out)))).await.is_err()
                    {
                        return;
                    }
                }
            }
            let tail = {
                let vault = vault_arc.lock().expect("vault mutex poisoned");
                rehydrator.finish(&vault)
            };
            if !tail.is_empty() {
                let _ = tx.send(Ok(Frame::data(Bytes::from(tail)))).await;
            }
        });

        Ok(resp_builder.body(ProxyBody::stream(rx))?)
    } else {
        let mut resp_bytes = collect_body(resp_body).await?;

        if is_json_resp && !resp_bytes.is_empty() {
            if let Ok(mut json) = serde_json::from_slice::<Value>(&resp_bytes) {
                let egress_guard = state.egress_guard.load(Ordering::Relaxed);
                {
                    let vault = state.vault.lock().expect("vault mutex poisoned");
                    crate::tool_calls::rehydrate_json_strings_with_guard(&mut json, &vault, egress_guard);
                }
                if let Ok(serialized) = serde_json::to_vec(&json) {
                    resp_bytes = serialized;
                }
            }
        }
        if is_json_resp {
            resp_builder = resp_builder.header(CONTENT_LENGTH, resp_bytes.len().to_string());
        }

        Ok(resp_builder.body(ProxyBody::from_vec(resp_bytes))?)
    }
}
