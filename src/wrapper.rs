//! One-command CLI launchers (`blindghost claude`, `blindghost codex`).
//!
//! Spawns an ephemeral local proxy on `127.0.0.1:0`, injects the matching
//! base URL environment variable (`ANTHROPIC_BASE_URL` or `OPENAI_BASE_URL`),
//! runs the target CLI, forwards its exit code, and tears down the proxy task
//! (wiping the in-memory vault on drop).

use std::io;
use std::process::{Command, ExitCode};

use crate::config::Config;
use crate::proxy::start_proxy;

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

/// Starts an ephemeral proxy and runs `binary` with its base URL pointing at
/// the proxy. Useful for both production CLI launches and integration tests.
pub async fn run_wrapped_command(
    config: Config,
    env_var: &str,
    binary: &str,
    args: &[String],
) -> io::Result<ExitCode> {
    let (proxy_addr, proxy_handle) = start_proxy(config)
        .await
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e.to_string()))?;

    let proxy_url = format!("http://{proxy_addr}");
    eprintln!("blindghost dashboard: {proxy_url}/__blindghost/");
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

/// Convenience wrapper for `blindghost claude` and `blindghost codex`.
pub async fn run_agent(agent: AgentKind, config: Config, args: &[String]) -> io::Result<ExitCode> {
    run_wrapped_command(config, agent.env_var(), agent.binary_name(), args).await
}
