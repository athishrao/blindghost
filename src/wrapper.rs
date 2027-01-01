//! One-command CLI launchers (`blindghost claude`, `blindghost codex`, `blindghost agy`).
//!
//! Attaches to a shared local Blindghost daemon on `127.0.0.1:8787` (or starts
//! one if not already running), registers an isolated session with its own
//! in-memory vault (`/s/<id>`), runs the target CLI, and deletes the session
//! on exit so its vault is wiped immediately.

use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::process::{Command, ExitCode, Stdio};
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::config::Config;
use crate::model::inspect_local_models;
use crate::proxy::{ProxyError, ProxyState};

pub const PREFERRED_AGENT_PORT: u16 = 8787;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentKind {
    Claude,
    Codex,
    Agy,
}

impl AgentKind {
    pub fn binary_name(self) -> &'static str {
        match self {
            AgentKind::Claude => "claude",
            AgentKind::Codex => "codex",
            AgentKind::Agy => "agy",
        }
    }

    pub fn env_var(self) -> &'static str {
        match self {
            AgentKind::Claude => "ANTHROPIC_BASE_URL",
            AgentKind::Codex => "OPENAI_BASE_URL",
            AgentKind::Agy => "GOOGLE_GEMINI_BASE_URL",
        }
    }
}

fn open_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let program = "open";
    #[cfg(all(unix, not(target_os = "macos")))]
    let program = "xdg-open";
    #[cfg(not(unix))]
    return;

    let _ = Command::new(program)
        .arg(url)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

/// Sends a minimal HTTP/1.1 request to a loopback Blindghost daemon.
async fn daemon_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Option<(u16, String)> {
    let mut stream = TcpStream::connect(addr).await.ok()?;
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes()).await.ok()?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp).await.ok()?;
    let (head, resp_body) = resp.split_once("\r\n\r\n")?;
    let status = head
        .lines()
        .next()?
        .split_whitespace()
        .nth(1)?
        .parse::<u16>()
        .ok()?;
    Some((status, resp_body.to_string()))
}

async fn try_register_session(addr: SocketAddr, label: &str) -> Option<(String, String)> {
    let body = serde_json::json!({ "label": label }).to_string();
    let (status, resp_body) =
        daemon_request(addr, "POST", "/__blindghost/api/sessions", Some(&body)).await?;
    if status != 201 {
        return None;
    }
    let v: Value = serde_json::from_str(&resp_body).ok()?;
    let id = v.get("id")?.as_str()?.to_string();
    let prefix = v.get("base_url_prefix")?.as_str()?.to_string();
    Some((id, prefix))
}

async fn delete_remote_session(addr: SocketAddr, id: &str) {
    let path = format!("/__blindghost/api/sessions/{id}");
    let _ = daemon_request(addr, "DELETE", &path, None).await;
}

/// Starts a local proxy and runs `binary` with its base URL pointing at the
/// proxy. Useful for both production CLI launches and integration tests.
pub async fn run_wrapped_command(
    config: Config,
    env_var: &str,
    binary: &str,
    args: &[String],
) -> io::Result<ExitCode> {
    run_wrapped_command_with_options(config, env_var, binary, args, false).await
}

pub async fn run_wrapped_command_with_options(
    config: Config,
    env_var: &str,
    binary: &str,
    args: &[String],
    open_dashboard: bool,
) -> io::Result<ExitCode> {
    let has_ner_model = config.ner_model.is_some();
    let target_addr = if config.bind_addr.port() == 0 {
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), PREFERRED_AGENT_PORT)
    } else {
        config.bind_addr
    };

    // 1. Attach to an existing Blindghost daemon on target_addr if one is running.
    let mut attached_remote: Option<(SocketAddr, String, String)> = None;
    if let Some((session_id, prefix)) = try_register_session(target_addr, binary).await {
        attached_remote = Some((target_addr, session_id, prefix));
    }

    let (proxy_addr, session_id, base_url_prefix, owned_server) =
        if let Some((addr, id, prefix)) = attached_remote {
            (addr, id, prefix, None)
        } else {
            // 2. Otherwise start a local daemon on target_addr (falling back to :0 if occupied by another app).
            let target_cfg = Config {
                bind_addr: target_addr,
                ..config.clone()
            };
            let (addr, handle, state) = match start_proxy_with_state(target_cfg).await {
                Ok(ok) => ok,
                Err(ProxyError::Io(e)) if e.kind() == io::ErrorKind::AddrInUse => {
                    let ephemeral_cfg = Config {
                        bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
                        ..config
                    };
                    let (ep_addr, ep_handle, ep_state) = start_proxy_with_state(ephemeral_cfg)
                        .await
                        .map_err(|err| io::Error::new(io::ErrorKind::Other, err.to_string()))?;
                    eprintln!(
                        "blindghost: port {} is used by another process; using http://{ep_addr}/__blindghost/",
                        target_addr.port()
                    );
                    (ep_addr, ep_handle, ep_state)
                }
                Err(err) => {
                    return Err(io::Error::new(io::ErrorKind::Other, err.to_string()));
                }
            };
            let session = state.create_session(binary.to_string());
            let prefix = format!("/s/{}", session.id);
            (addr, session.id.clone(), prefix, Some((handle, state)))
        };

    let dashboard_url = format!("http://{proxy_addr}/__blindghost/");
    let injected_base_url = format!("http://{proxy_addr}{base_url_prefix}");
    if owned_server.is_none() {
        eprintln!("blindghost: attached session #{session_id} to {dashboard_url}");
    } else {
        eprintln!("blindghost dashboard: {dashboard_url} (session #{session_id})");
    }
    if owned_server.is_some() && !has_ner_model {
        let local = inspect_local_models();
        if !local.blink_ready && !local.onnx_ready {
            eprintln!("blindghost tip: run 'blindghost model pull' to also catch free-text names & addresses");
        }
    }
    if open_dashboard {
        open_browser(&dashboard_url);
    }

    let status = Command::new(binary)
        .args(args)
        .env(env_var, &injected_base_url)
        .status();

    // Always wipe this session's vault immediately on exit.
    if let Some((handle, state)) = owned_server {
        state.remove_session(&session_id);
        // If another concurrent session attached to our daemon, stay alive until it exits.
        while !state.sessions.lock().expect("sessions poisoned").is_empty() {
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        handle.abort();
        let _ = handle.await;
    } else {
        delete_remote_session(proxy_addr, &session_id).await;
    }

    let exit_status = status?;
    let code = exit_status.code().unwrap_or(1) as u8;
    Ok(ExitCode::from(code))
}

async fn start_proxy_with_state(
    config: Config,
) -> Result<(SocketAddr, tokio::task::JoinHandle<()>, Arc<ProxyState>), ProxyError> {
    crate::proxy::start_proxy_with_state(config).await
}

/// Convenience wrapper for `blindghost claude`, `blindghost codex`, and `blindghost agy`.
pub async fn run_agent(agent: AgentKind, config: Config, args: &[String]) -> io::Result<ExitCode> {
    run_agent_with_options(agent, config, args, false).await
}

pub async fn run_agent_with_options(
    agent: AgentKind,
    config: Config,
    args: &[String],
    open_dashboard: bool,
) -> io::Result<ExitCode> {
    run_wrapped_command_with_options(
        config,
        agent.env_var(),
        agent.binary_name(),
        args,
        open_dashboard,
    )
    .await
}
