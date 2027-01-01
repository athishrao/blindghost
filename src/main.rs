use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use blindghost::config::{
    Config, DEFAULT_ANTHROPIC_UPSTREAM, DEFAULT_BIND_ADDR, DEFAULT_GEMINI_UPSTREAM,
    DEFAULT_OPENAI_UPSTREAM,
};
use blindghost::detect::ner::{NerMode, NerModeChoice};
use blindghost::model::{
    default_model_dir, default_model_mode, default_model_sha256, default_model_url,
    inspect_local_models, pull_model, PullOptions,
};
use blindghost::proxy::start_proxy;
use blindghost::scan::scan_path;
use blindghost::selftest::run_proxy_self_test;
use blindghost::wrapper::{run_agent_with_options, AgentKind};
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
        /// Open the local dashboard in your default browser on launch
        #[arg(long)]
        open: bool,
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
        /// Open the local dashboard in your default browser on launch
        #[arg(long)]
        open: bool,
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
        /// Open the local dashboard in your default browser on launch
        #[arg(long)]
        open: bool,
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
    /// Download, inspect, or locate optional local NER model bundles
    Model {
        #[command(subcommand)]
        action: ModelCommands,
    },
}

#[derive(Debug, Subcommand)]
enum ModelCommands {
    /// Download a pre-trained NER model bundle into the local cache
    Pull {
        /// Download the macOS CoreML Blink bundle (default on Apple Silicon)
        #[arg(long, conflicts_with = "onnx")]
        blink: bool,
        /// Download the cross-platform CPU INT8 ONNX bundle
        #[arg(long, conflicts_with = "blink")]
        onnx: bool,
        /// Override the download URL (or set BLINDGHOST_MODEL_URL)
        #[arg(long)]
        url: Option<String>,
        /// Optional expected SHA-256 hex digest to verify before extracting
        #[arg(long)]
        sha256: Option<String>,
        /// Override the destination cache directory
        #[arg(long)]
        dest: Option<PathBuf>,
    },
    /// Show which local models, worker binary, and ANE support are available
    Status,
    /// Print the cache path for the selected model bundle
    Path {
        #[arg(long, conflicts_with = "onnx")]
        blink: bool,
        #[arg(long, conflicts_with = "blink")]
        onnx: bool,
    },
}

fn resolve_cli_model_dir(ner_model: Option<PathBuf>, ner_mode: CliNerMode) -> Option<PathBuf> {
    if ner_model.is_some() {
        return ner_model;
    }
    match ner_mode {
        CliNerMode::Blink => default_model_dir(NerMode::Blink),
        CliNerMode::Onnx => default_model_dir(NerMode::Standard),
        CliNerMode::Auto => None,
    }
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
                ner_model: resolve_cli_model_dir(ner_model, ner_mode),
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
            open,
            args,
        } => {
            let cfg = Config {
                anthropic_upstream,
                ner_model: resolve_cli_model_dir(ner_model, ner_mode),
                ner_mode: ner_mode.into(),
                ..Config::default()
            };
            match run_agent_with_options(AgentKind::Claude, cfg, &args, open).await {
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
            open,
            args,
        } => {
            let cfg = Config {
                openai_upstream,
                ner_model: resolve_cli_model_dir(ner_model, ner_mode),
                ner_mode: ner_mode.into(),
                ..Config::default()
            };
            match run_agent_with_options(AgentKind::Codex, cfg, &args, open).await {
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
            open,
            args,
        } => {
            let cfg = Config {
                gemini_upstream,
                ner_model: resolve_cli_model_dir(ner_model, ner_mode),
                ner_mode: ner_mode.into(),
                ..Config::default()
            };
            match run_agent_with_options(AgentKind::Agy, cfg, &args, open).await {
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
        Commands::Model { action } => match action {
            ModelCommands::Pull {
                blink,
                onnx,
                url,
                sha256,
                dest,
            } => {
                let mode = if blink {
                    NerMode::Blink
                } else if onnx {
                    NerMode::Standard
                } else {
                    default_model_mode()
                };
                let mode_name = match mode {
                    NerMode::Blink => "blink (CoreML ANE)",
                    NerMode::Standard => "onnx (CPU INT8)",
                };
                let dest = match dest.or_else(|| default_model_dir(mode)) {
                    Some(d) => d,
                    None => {
                        eprintln!("blindghost model pull error: could not determine cache directory (pass --dest)");
                        return ExitCode::FAILURE;
                    }
                };
                let url = url
                    .or_else(|| std::env::var("BLINDGHOST_MODEL_URL").ok().filter(|s| !s.is_empty()))
                    .unwrap_or_else(|| default_model_url(mode).to_string());
                let sha256 = sha256.or_else(|| default_model_sha256(&url).map(str::to_string));
                println!("Pulling {mode_name} model:");
                println!("  from: {url}");
                println!("  into: {}", dest.display());
                match pull_model(&PullOptions {
                    mode,
                    url,
                    sha256,
                    dest,
                }) {
                    Ok(bundle) => {
                        println!("Ready: {}", bundle.dir.display());
                        match mode {
                            NerMode::Blink => println!("Run with: blindghost claude --ner-mode blink"),
                            NerMode::Standard => println!("Run with: blindghost claude --ner-mode onnx"),
                        }
                        ExitCode::SUCCESS
                    }
                    Err(err) => {
                        eprintln!("blindghost model pull error: {err}");
                        ExitCode::FAILURE
                    }
                }
            }
            ModelCommands::Status => {
                let st = inspect_local_models();
                println!("Apple Neural Engine: {}", if st.has_ane { "yes" } else { "no" });
                println!(
                    "ner_worker binary:   {}",
                    st.ner_worker
                        .as_deref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "not found".to_string())
                );
                println!(
                    "Blink model (ANE):   {} ({})",
                    if st.blink_ready { "ready" } else { "not cached" },
                    st.blink_dir
                        .as_deref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "unknown path".to_string())
                );
                println!(
                    "ONNX model (CPU):    {} ({})",
                    if st.onnx_ready { "ready" } else { "not cached" },
                    st.onnx_dir
                        .as_deref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "unknown path".to_string())
                );
                ExitCode::SUCCESS
            }
            ModelCommands::Path { blink, onnx } => {
                let mode = if blink {
                    NerMode::Blink
                } else if onnx {
                    NerMode::Standard
                } else {
                    default_model_mode()
                };
                match default_model_dir(mode) {
                    Some(dir) => {
                        println!("{}", dir.display());
                        ExitCode::SUCCESS
                    }
                    None => {
                        eprintln!("blindghost model path error: could not determine cache directory");
                        ExitCode::FAILURE
                    }
                }
            }
        },
    }
}
