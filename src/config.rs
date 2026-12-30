use std::net::SocketAddr;
use std::path::PathBuf;

use crate::detect::ner::NerModeChoice;

pub const DEFAULT_ANTHROPIC_UPSTREAM: &str = "https://api.anthropic.com";
pub const DEFAULT_OPENAI_UPSTREAM: &str = "https://api.openai.com";
pub const DEFAULT_GEMINI_UPSTREAM: &str = "https://generativelanguage.googleapis.com";
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:0";

#[derive(Debug, Clone)]
pub struct Config {
    pub bind_addr: SocketAddr,
    pub anthropic_upstream: String,
    pub openai_upstream: String,
    pub gemini_upstream: String,
    /// Optional directory containing a CoreML Blink bundle (`model.mlpackage` / `model.mlmodelc`)
    /// or ONNX model (`model.int8.onnx` / `model.onnx`), plus `tokenizer.json` and `labels.json`.
    pub ner_model: Option<PathBuf>,
    /// Execution mode when `ner_model` is provided (`auto`, `blink`, or `onnx`).
    pub ner_mode: NerModeChoice,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bind_addr: DEFAULT_BIND_ADDR
                .parse()
                .expect("default bind address must be valid"),
            anthropic_upstream: DEFAULT_ANTHROPIC_UPSTREAM.to_string(),
            openai_upstream: DEFAULT_OPENAI_UPSTREAM.to_string(),
            gemini_upstream: DEFAULT_GEMINI_UPSTREAM.to_string(),
            ner_model: None,
            ner_mode: NerModeChoice::Auto,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_uses_loopback_and_https_upstreams() {
        let cfg = Config::default();
        assert!(cfg.bind_addr.ip().is_loopback());
        assert!(cfg.anthropic_upstream.starts_with("https://"));
        assert!(cfg.openai_upstream.starts_with("https://"));
        assert!(cfg.gemini_upstream.starts_with("https://"));
    }
}
