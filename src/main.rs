use std::net::SocketAddr;
use std::process::ExitCode;

use blindfold::config::{
    Config, DEFAULT_ANTHROPIC_UPSTREAM, DEFAULT_BIND_ADDR, DEFAULT_OPENAI_UPSTREAM,
};
use blindfold::proxy::start_proxy;
use blindfold::selftest::run_proxy_self_test;
use blindfold::wrapper::{run_agent, AgentKind};
use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "blindfold",
    version,
    about = "Local proxy that keeps secrets and personal data out of AI coding agent traffic"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run the standalone local proxy
    Proxy {
        #[arg(long, default_value = DEFAULT_BIND_ADDR)]
        bind: SocketAddr,
        #[arg(long, default_value = DEFAULT_ANTHROPIC_UPSTREAM)]
        anthropic_upstream: String,
        #[arg(long, default_value = DEFAULT_OPENAI_UPSTREAM)]
        openai_upstream: String,
    },
    /// Launch Claude Code routed through an ephemeral local proxy
    Claude {
        #[arg(long, default_value = DEFAULT_ANTHROPIC_UPSTREAM)]
        anthropic_upstream: String,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Launch Codex CLI routed through an ephemeral local proxy
    Codex {
        #[arg(long, default_value = DEFAULT_OPENAI_UPSTREAM)]
        openai_upstream: String,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Plant fake secrets/PII, run them through the scrubber, and report what gets caught
    Test,
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    match cli.command {
        Commands::Proxy {
            bind,
            anthropic_upstream,
            openai_upstream,
        } => {
            let cfg = Config {
                bind_addr: bind,
                anthropic_upstream,
                openai_upstream,
            };
            match start_proxy(cfg).await {
                Ok((addr, handle)) => {
                    println!("blindfold v{} listening on http://{addr}", blindfold::VERSION);
                    let _ = tokio::signal::ctrl_c().await;
                    handle.abort();
                    let _ = handle.await;
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("blindfold error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Claude {
            anthropic_upstream,
            args,
        } => {
            let cfg = Config {
                anthropic_upstream,
                ..Config::default()
            };
            match run_agent(AgentKind::Claude, cfg, &args).await {
                Ok(code) => code,
                Err(err) => {
                    eprintln!("blindfold claude error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Codex {
            openai_upstream,
            args,
        } => {
            let cfg = Config {
                openai_upstream,
                ..Config::default()
            };
            match run_agent(AgentKind::Codex, cfg, &args).await {
                Ok(code) => code,
                Err(err) => {
                    eprintln!("blindfold codex error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Test => {
            let results = run_proxy_self_test().await;
            let mut unexpected_fail = false;
            println!(
                "blindfold v{} proxy self-test (synthetic probes over loopback HTTP)\n",
                blindfold::VERSION
            );
            for r in &results {
                if !r.passed && (r.expected_caught || r.detail == "MANGLED") {
                    unexpected_fail = true;
                }
                println!("  [{}] {}", r.detail, r.label);
            }
            println!(
                "\nNOTED items are known limits (free-text names and addresses are not detected)."
            );
            if unexpected_fail {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
    }
}
