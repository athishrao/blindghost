//! Local HTTP/HTTPS forward proxy powered by `tokio` + `hyper` + `rustls`.
//!
//! - Supports real HTTPS upstreams via `tokio-rustls` + `webpki-roots`.
//! - Streams SSE responses live through `StreamRehydrator` chunk by chunk.
//! - Fails closed: blocks non-empty compressed, non-JSON, or unparseable
//!   request bodies instead of forwarding them unscanned.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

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
    #[error("invalid TLS server name '{0}'")]
    InvalidServerName(String),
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
    pub detector: Detector,
    pub vault: Arc<Mutex<Vault>>,
    pub tls_connector: TlsConnector,
    pub next_request_id: AtomicU64,
}

impl ProxyState {
    pub fn new(config: Config) -> Self {
        let mut root_store = RootCertStore::empty();
        root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let tls_config = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .expect("ring TLS provider supports default protocol versions")
            .with_root_certificates(root_store)
            .with_no_client_auth();

        Self {
            config,
            detector: Detector::new(),
            vault: Arc::new(Mutex::new(Vault::new())),
            tls_connector: TlsConnector::from(Arc::new(tls_config)),
            next_request_id: AtomicU64::new(1),
        }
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
) -> Result<Response<ProxyBody>, Infallible> {
    match forward_request(req, state).await {
        Ok(resp) => Ok(resp),
        Err(err) => {
            let status = err.status_code();
            let body = serde_json::json!({
                "error": "blindfold_proxy_error",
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
    let mut body_bytes = collect_body(incoming_body).await?;
    let mut modified = false;

    // Fail closed on any non-empty body we cannot inspect.
    if !body_bytes.is_empty() {
        if let Some(enc) = parts.headers.get(CONTENT_ENCODING) {
            let val = enc.to_str().unwrap_or("<binary>").to_string();
            return Err(ProxyError::CompressedRequestBlocked(val));
        }

        let content_type = parts
            .headers
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !content_type.to_ascii_lowercase().contains("application/json") {
            return Err(ProxyError::NonJsonRequestBlocked(
                if content_type.is_empty() {
                    "<missing>".to_string()
                } else {
                    content_type.to_string()
                },
            ));
        }

        let mut json: Value = serde_json::from_slice(&body_bytes)
            .map_err(|_| ProxyError::InvalidJsonRequestBlocked)?;

        let report = {
            let mut vault = state.vault.lock().expect("vault mutex poisoned");
            scrub_json_payload(&mut json, &state.detector, &mut vault)
        };
        if !report.is_empty() {
            body_bytes =
                serde_json::to_vec(&json).map_err(|_| ProxyError::InvalidJsonRequestBlocked)?;
            modified = true;
        }
    }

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

        tokio::spawn(async move {
            let mut rehydrator = StreamRehydrator::new(req_id);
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
                {
                    let vault = state.vault.lock().expect("vault mutex poisoned");
                    crate::tool_calls::rehydrate_json_strings(&mut json, &vault);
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
