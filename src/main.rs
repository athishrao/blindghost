use std::net::SocketAddr;
use std::path::PathBuf;

use blindfold::config::{Config, DEFAULT_ANTHROPIC_UPSTREAM, DEFAULT_BIND_ADDR, DEFAULT_OPENAI_UPSTREAM};
use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "blindfold",
    version,
    about = "Zero-dependency local PHI/PII/secret scrubber proxy for AI coding agents"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run the standalone local scrubber proxy
    Proxy {
        #[arg(long, default_value = DEFAULT_BIND_ADDR)]
        bind: SocketAddr,
        #[arg(long, default_value = DEFAULT_ANTHROPIC_UPSTREAM)]
        anthropic_upstream: String,
        #[arg(long, default_value = DEFAULT_OPENAI_UPSTREAM)]
        openai_upstream: String,
        #[arg(long)]
        audit_log: Option<PathBuf>,
    },
    /// Launch Claude Code routed through an ephemeral local proxy (Checkpoint 6)
    Claude {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Launch Codex CLI routed through an ephemeral local proxy (Checkpoint 6)
    Codex {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Proxy {
            bind,
            anthropic_upstream,
            openai_upstream,
            audit_log,
        } => {
            let cfg = Config {
                bind_addr: bind,
                anthropic_upstream,
                openai_upstream,
                audit_log,
            };
            println!(
                "blindfold v{} proxy scaffold (bind: {}, anthropic: {}, openai: {})",
                blindfold::VERSION,
                cfg.bind_addr,
                cfg.anthropic_upstream,
                cfg.openai_upstream
            );
            println!("Note: proxy server will be wired in Checkpoint 3.");
        }
        Commands::Claude { args } => {
            println!("blindfold claude launcher (args: {:?}) — coming in Checkpoint 6.", args);
        }
        Commands::Codex { args } => {
            println!("blindfold codex launcher (args: {:?}) — coming in Checkpoint 6.", args);
        }
    }
}
