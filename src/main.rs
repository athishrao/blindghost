use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use blindghost::config::{
    Config, DEFAULT_ANTHROPIC_UPSTREAM, DEFAULT_BIND_ADDR, DEFAULT_GEMINI_UPSTREAM,
    DEFAULT_OPENAI_UPSTREAM,
};
use blindghost::detect::ner::NerModeChoice;
use blindghost::proxy::start_proxy;
use blindghost::scan::scan_path;
use blindghost::selftest::run_proxy_self_test;
use blindghost::wrapper::{run_agent, AgentKind};
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Debug, Clone, Copy, ValueEnum, Default)]
enum CliNerMode {
    #[default]
    Auto,
    Blink,
    Onnx,
}

impl From<CliNerMode> for NerModeChoice {
    fn from(m: CliNerMode) -> Self {
        match m {
            CliNerMode::Auto => NerModeChoice::Auto,
            CliNerMode::Blink => NerModeChoice::Blink,
            CliNerMode::Onnx => NerModeChoice::Onnx,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "blindghost",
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
        #[arg(long, default_value = DEFAULT_GEMINI_UPSTREAM)]
        gemini_upstream: String,
        #[arg(long)]
        ner_model: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliNerMode::Auto)]
        ner_mode: CliNerMode,
    },
    /// Launch Claude Code routed through an ephemeral local proxy
    Claude {
        #[arg(long, default_value = DEFAULT_ANTHROPIC_UPSTREAM)]
        anthropic_upstream: String,
        #[arg(long)]
        ner_model: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliNerMode::Auto)]
        ner_mode: CliNerMode,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Launch Codex CLI routed through an ephemeral local proxy
    Codex {
        #[arg(long, default_value = DEFAULT_OPENAI_UPSTREAM)]
        openai_upstream: String,
        #[arg(long)]
        ner_model: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliNerMode::Auto)]
        ner_mode: CliNerMode,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Launch Antigravity CLI (agy) routed through an ephemeral local proxy (requires GEMINI_API_KEY + modelProvider: "gemini")
    Agy {
        #[arg(long, default_value = DEFAULT_GEMINI_UPSTREAM)]
        gemini_upstream: String,
        #[arg(long)]
        ner_model: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliNerMode::Auto)]
        ner_mode: CliNerMode,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Scan a file or directory for secrets/PII covered by active rules (never prints raw values)
    Scan {
        #[arg(default_value = ".")]
        path: PathBuf,
    },
    /// Plant fake secrets/PII, run them through the scrubber, and report what gets caught
    Test {
        #[arg(long)]
        ner_model: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    match cli.command {
        Commands::Proxy {
            bind,
            anthropic_upstream,
            openai_upstream,
            gemini_upstream,
            ner_model,
            ner_mode,
        } => {
            let cfg = Config {
                bind_addr: bind,
                anthropic_upstream,
                openai_upstream,
                gemini_upstream,
                ner_model,
                ner_mode: ner_mode.into(),
            };
            match start_proxy(cfg).await {
                Ok((addr, handle)) => {
                    println!("blindghost v{} listening on http://{addr}", blindghost::VERSION);
                    println!("dashboard: http://{addr}/__blindghost/");
                    let _ = tokio::signal::ctrl_c().await;
                    handle.abort();
                    let _ = handle.await;
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("blindghost error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Claude {
            anthropic_upstream,
            ner_model,
            ner_mode,
            args,
        } => {
            let cfg = Config {
                anthropic_upstream,
                ner_model,
                ner_mode: ner_mode.into(),
                ..Config::default()
            };
            match run_agent(AgentKind::Claude, cfg, &args).await {
                Ok(code) => code,
                Err(err) => {
                    eprintln!("blindghost claude error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Codex {
            openai_upstream,
            ner_model,
            ner_mode,
            args,
        } => {
            let cfg = Config {
                openai_upstream,
                ner_model,
                ner_mode: ner_mode.into(),
                ..Config::default()
            };
            match run_agent(AgentKind::Codex, cfg, &args).await {
                Ok(code) => code,
                Err(err) => {
                    eprintln!("blindghost codex error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Agy {
            gemini_upstream,
            ner_model,
            ner_mode,
            args,
        } => {
            let cfg = Config {
                gemini_upstream,
                ner_model,
                ner_mode: ner_mode.into(),
                ..Config::default()
            };
            match run_agent(AgentKind::Agy, cfg, &args).await {
                Ok(code) => code,
                Err(err) => {
                    eprintln!("blindghost agy error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Scan { path } => {
            let summary = scan_path(&path);
            println!(
                "blindghost scan: {} files scanned, {} findings (raw values never printed)\n",
                summary.files_scanned,
                summary.findings.len()
            );
            for f in &summary.findings {
                println!("  {}:{}  {}", f.path.display(), f.line, f.rule_id);
            }
            if !summary.counts_by_rule.is_empty() {
                println!("\nBy rule:");
                for (rule, count) in &summary.counts_by_rule {
                    println!("  {rule:<26} {count}");
                }
            }
            ExitCode::SUCCESS
        }
        Commands::Test { ner_model } => {
            let results = run_proxy_self_test(ner_model).await;
            let mut unexpected_fail = false;
            println!(
                "blindghost v{} proxy self-test (synthetic probes over loopback HTTP)\n",
                blindghost::VERSION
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
