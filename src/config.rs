use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use crate::detect::ner::NerModeChoice;

pub const DEFAULT_ANTHROPIC_UPSTREAM: &str = "https://api.anthropic.com";
pub const DEFAULT_OPENAI_UPSTREAM: &str = "https://api.openai.com";
pub const DEFAULT_GEMINI_UPSTREAM: &str = "https://generativelanguage.googleapis.com";
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:0";
pub const DEFAULT_DASHBOARD_PORT: u16 = 8787;

/// Non-sensitive user preferences saved by `blindghost init`.
/// Secrets and vault entries are never written to disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserPrefs {
    pub port: u16,
    /// One of `"regex"`, `"blink"`, or `"onnx"`.
    pub ner_mode: String,
    pub open_dashboard: bool,
}

impl Default for UserPrefs {
    fn default() -> Self {
        Self {
            port: DEFAULT_DASHBOARD_PORT,
            ner_mode: "regex".to_string(),
            open_dashboard: false,
        }
    }
}

impl UserPrefs {
    pub fn bind_addr(&self) -> SocketAddr {
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), self.port)
    }

    pub fn to_toml(&self) -> String {
        format!(
            "# Blindghost preferences (no secrets or vault data are ever stored here)\nport = {}\nner_mode = \"{}\"\nopen_dashboard = {}\n",
            self.port, self.ner_mode, self.open_dashboard
        )
    }

    pub fn parse_toml(input: &str) -> Self {
        let mut prefs = Self::default();
        for raw in input.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            let Some((key, val)) = line.split_once('=') else {
                continue;
            };
            let key = key.trim();
            let val = val.trim().trim_matches('"');
            match key {
                "port" => {
                    if let Ok(p) = val.parse::<u16>() {
                        if p > 0 {
                            prefs.port = p;
                        }
                    }
                }
                "ner_mode" => match val {
                    "regex" | "blink" | "onnx" => prefs.ner_mode = val.to_string(),
                    _ => {}
                },
                "open_dashboard" => {
                    if let Ok(b) = val.parse::<bool>() {
                        prefs.open_dashboard = b;
                    }
                }
                _ => {}
            }
        }
        prefs
    }
}

/// Returns `~/.config/blindghost/config.toml` (respecting `XDG_CONFIG_HOME`).
pub fn user_config_path() -> Option<PathBuf> {
    let base = if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            PathBuf::from(xdg)
        } else {
            return None;
        }
    } else if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            PathBuf::from(home).join(".config")
        } else {
            return None;
        }
    } else {
        return None;
    };
    Some(base.join("blindghost").join("config.toml"))
}

pub fn load_user_prefs() -> Option<UserPrefs> {
    let path = user_config_path()?;
    let content = std::fs::read_to_string(path).ok()?;
    Some(UserPrefs::parse_toml(&content))
}

pub fn save_user_prefs(prefs: &UserPrefs) -> std::io::Result<PathBuf> {
    let path = user_config_path().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "could not determine config directory (set HOME or XDG_CONFIG_HOME)",
        )
    })?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, prefs.to_toml())?;
    Ok(path)
}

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

    #[test]
    fn user_prefs_round_trip_toml() {
        let prefs = UserPrefs {
            port: 9090,
            ner_mode: "blink".to_string(),
            open_dashboard: true,
        };
        let parsed = UserPrefs::parse_toml(&prefs.to_toml());
        assert_eq!(parsed, prefs);
    }

    #[test]
    fn user_prefs_parse_ignores_invalid_values_and_comments() {
        let parsed = UserPrefs::parse_toml(
            "# comment\nport = 0\nner_mode = \"unknown\"\nopen_dashboard = nope\n",
        );
        assert_eq!(parsed, UserPrefs::default());
    }
}
