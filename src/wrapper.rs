//! One-command CLI launchers (`blindghost claude`, `blindghost codex`).
//!
//! Spawns a local proxy (preferring `127.0.0.1:8787`, falling back to an
//! ephemeral port `127.0.0.1:0` if taken), injects the matching base URL
//! environment variable (`ANTHROPIC_BASE_URL` or `OPENAI_BASE_URL`), runs the
//! target CLI, forwards its exit code, and tears down the proxy task (wiping
//! the in-memory vault on drop).

use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::process::{Command, ExitCode, Stdio};

use crate::config::Config;
use crate::model::inspect_local_models;
use crate::proxy::{start_proxy, ProxyError};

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

async fn bind_agent_proxy(
    config: Config,
) -> Result<(SocketAddr, tokio::task::JoinHandle<()>), ProxyError> {
    let target = if config.bind_addr.port() == 0 {
        Config {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), PREFERRED_AGENT_PORT),
            ..config.clone()
        }
    } else {
        config.clone()
    };
    match start_proxy(target).await {
        Ok(started) => Ok(started),
        Err(ProxyError::Io(e)) if e.kind() == io::ErrorKind::AddrInUse => {
            let ephemeral = Config {
                bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
                ..config
            };
            start_proxy(ephemeral).await
        }
        Err(err) => Err(err),
    }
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
    let (proxy_addr, proxy_handle) = bind_agent_proxy(config)
        .await
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e.to_string()))?;

    let proxy_url = format!("http://{proxy_addr}");
    let dashboard_url = format!("{proxy_url}/__blindghost/");
    eprintln!("blindghost dashboard: {dashboard_url}");
    if !has_ner_model {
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
        .env(env_var, &proxy_url)
        .status();

    // Always abort the proxy task so the in-memory vault is dropped immediately.
    proxy_handle.abort();
    let _ = proxy_handle.await;

    let exit_status = status?;
    let code = exit_status.code().unwrap_or(1) as u8;
    Ok(ExitCode::from(code))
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
