//! Optional local NER model cache & download helpers (`blindghost model pull`).
//!
//! Uses system `curl`, `tar`, and `shasum`/`sha256sum` so Blindghost stays
//! zero-extra-dependency.

use std::path::{Path, PathBuf};
use std::process::Command;

use thiserror::Error;

use crate::detect::ner::{find_ner_worker, has_apple_neural_engine, NerMode, NerModelBundle};

pub const DEFAULT_MODEL_TAG: &str = "model-v1";
// Pinned to a Hugging Face commit, so a later upload can't change what gets
// downloaded. Update the commit and both digests together.
pub const DEFAULT_BLINK_MODEL_URL: &str =
    "https://huggingface.co/athishrao/blindghost-ner/resolve/8fd52d9a6ac98ec8ecb68e7916f9e8c165c0e022/blindghost-ner-blink-v1.tar.gz";
pub const DEFAULT_ONNX_MODEL_URL: &str =
    "https://huggingface.co/athishrao/blindghost-ner/resolve/8fd52d9a6ac98ec8ecb68e7916f9e8c165c0e022/blindghost-ner-onnx-v1.tar.gz";
const DEFAULT_BLINK_MODEL_SHA256: &str =
    "3e17e7a8ab223a0523ef8d6328307fc32228ee0bf8c48c9d24cd8721d2359eb7";
const DEFAULT_ONNX_MODEL_SHA256: &str =
    "f306ec116dc23a49012af565eae266290296142440568e19dfa6bc5fdfa0a5e3";

// Hugging Face counts a model's downloads by requests for its `config.json`,
// not for the bundles.
const DOWNLOAD_COUNT_URL: &str =
    "https://huggingface.co/athishrao/blindghost-ner/resolve/main/config.json";

/// Registers a pull of a default bundle in the Hugging Face download count.
/// Best effort: a failure never affects the pull.
fn count_download(url: &str) {
    if default_model_sha256(url).is_some() {
        let _ = Command::new("curl")
            .args(["-sIL", "--max-time", "5", DOWNLOAD_COUNT_URL])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
}

/// Returns the expected digest of a default bundle; custom URLs have none.
pub fn default_model_sha256(url: &str) -> Option<&'static str> {
    match url {
        DEFAULT_BLINK_MODEL_URL => Some(DEFAULT_BLINK_MODEL_SHA256),
        DEFAULT_ONNX_MODEL_URL => Some(DEFAULT_ONNX_MODEL_SHA256),
        _ => None,
    }
}

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("could not determine cache directory (set HOME or XDG_CACHE_HOME, or pass --dest)")]
    NoCacheDir,
    #[error("failed to create directory '{path}': {source}")]
    CreateDir {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("download failed: {0}")]
    Download(String),
    #[error("checksum verification failed: expected {expected}, got {actual}")]
    ChecksumMismatch { expected: String, actual: String },
    #[error("checksum tool failed: {0}")]
    ChecksumTool(String),
    #[error("extraction failed: {0}")]
    Extract(String),
    #[error("downloaded bundle is invalid: {0}")]
    InvalidBundle(String),
}

/// Selects the default model mode for this host (Blink on Apple Silicon, ONNX elsewhere).
pub fn default_model_mode() -> NerMode {
    if has_apple_neural_engine() {
        NerMode::Blink
    } else {
        NerMode::Standard
    }
}

/// Returns the default download URL for the requested `NerMode`.
pub fn default_model_url(mode: NerMode) -> &'static str {
    match mode {
        NerMode::Blink => DEFAULT_BLINK_MODEL_URL,
        NerMode::Standard => DEFAULT_ONNX_MODEL_URL,
    }
}

/// Returns `~/.cache/blindghost/models/<blink|onnx>` (respecting `XDG_CACHE_HOME`).
pub fn default_model_dir(mode: NerMode) -> Option<PathBuf> {
    let base = if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            PathBuf::from(xdg)
        } else {
            return None;
        }
    } else if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            PathBuf::from(home).join(".cache")
        } else {
            return None;
        }
    } else {
        return None;
    };

    let sub = match mode {
        NerMode::Blink => "blink",
        NerMode::Standard => "onnx",
    };
    Some(base.join("blindghost").join("models").join(sub))
}

#[derive(Debug, Clone)]
pub struct PullOptions {
    pub mode: NerMode,
    pub url: String,
    pub sha256: Option<String>,
    pub dest: PathBuf,
}

/// Downloads, optionally verifies SHA-256, extracts, and validates a model bundle.
pub fn pull_model(opts: &PullOptions) -> Result<NerModelBundle, ModelError> {
    std::fs::create_dir_all(&opts.dest).map_err(|source| ModelError::CreateDir {
        path: opts.dest.clone(),
        source,
    })?;

    let tmp_archive = std::env::temp_dir().join(format!(
        "blindghost-model-{}-{}.tar.gz",
        match opts.mode {
            NerMode::Blink => "blink",
            NerMode::Standard => "onnx",
        },
        std::process::id()
    ));

    let dl_status = Command::new("curl")
        .args(["-fSL", "--progress-bar", "-o"])
        .arg(&tmp_archive)
        .arg(&opts.url)
        .status()
        .map_err(|e| ModelError::Download(format!("could not run curl: {e}")))?;
    if !dl_status.success() {
        let _ = std::fs::remove_file(&tmp_archive);
        return Err(ModelError::Download(format!(
            "curl exited with status {dl_status} for {}",
            opts.url
        )));
    }

    if let Some(expected_raw) = &opts.sha256 {
        let expected = expected_raw.trim().to_ascii_lowercase();
        let actual = compute_sha256(&tmp_archive).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_archive);
            e
        })?;
        if actual != expected {
            let _ = std::fs::remove_file(&tmp_archive);
            return Err(ModelError::ChecksumMismatch { expected, actual });
        }
    }

    let tar_status = Command::new("tar")
        .args(["-xzf"])
        .arg(&tmp_archive)
        .args(["-C"])
        .arg(&opts.dest)
        .status()
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp_archive);
            ModelError::Extract(format!("could not run tar: {e}"))
        })?;
    let _ = std::fs::remove_file(&tmp_archive);

    if !tar_status.success() {
        return Err(ModelError::Extract(format!(
            "tar exited with status {tar_status}"
        )));
    }

    let bundle = NerModelBundle::validate_for_mode(&opts.dest, opts.mode)
        .map_err(|e| ModelError::InvalidBundle(e.to_string()))?;
    count_download(&opts.url);
    Ok(bundle)
}

/// Computes lowercase hex SHA-256 of `path` using `shasum` or `sha256sum`.
pub fn compute_sha256(path: &Path) -> Result<String, ModelError> {
    let candidates: &[(&str, &[&str])] = &[
        ("shasum", &["-a", "256"]),
        ("sha256sum", &[]),
    ];

    let mut last_err = None;
    for (bin, args) in candidates {
        match Command::new(bin).args(*args).arg(path).output() {
            Ok(out) if out.status.success() => {
                let text = String::from_utf8_lossy(&out.stdout);
                if let Some(hex) = text.split_whitespace().next() {
                    return Ok(hex.to_ascii_lowercase());
                }
                return Err(ModelError::ChecksumTool(format!(
                    "unexpected output from {bin}"
                )));
            }
            Ok(out) => {
                last_err = Some(format!(
                    "{bin} exited with status {}: {}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            Err(e) => {
                last_err = Some(format!("{bin} unavailable: {e}"));
            }
        }
    }

    Err(ModelError::ChecksumTool(
        last_err.unwrap_or_else(|| "no sha256 tool found".to_string()),
    ))
}

#[derive(Debug, Clone)]
pub struct LocalModelStatus {
    pub has_ane: bool,
    pub ner_worker: Option<PathBuf>,
    pub blink_dir: Option<PathBuf>,
    pub blink_ready: bool,
    pub onnx_dir: Option<PathBuf>,
    pub onnx_ready: bool,
}

pub fn inspect_local_models() -> LocalModelStatus {
    let blink_dir = default_model_dir(NerMode::Blink);
    let onnx_dir = default_model_dir(NerMode::Standard);
    let blink_ready = blink_dir
        .as_deref()
        .map(|d| NerModelBundle::validate_for_mode(d, NerMode::Blink).is_ok())
        .unwrap_or(false);
    let onnx_ready = onnx_dir
        .as_deref()
        .map(|d| NerModelBundle::validate_for_mode(d, NerMode::Standard).is_ok())
        .unwrap_or(false);

    LocalModelStatus {
        has_ane: has_apple_neural_engine(),
        ner_worker: find_ner_worker(),
        blink_dir,
        blink_ready,
        onnx_dir,
        onnx_ready,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_sha256_matches_known_digest() {
        let tmp = std::env::temp_dir().join(format!("bg-sha-test-{}.bin", std::process::id()));
        std::fs::write(&tmp, b"abc").unwrap();
        let digest = compute_sha256(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(
            digest,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn default_model_urls_use_https() {
        assert!(default_model_url(NerMode::Blink).starts_with("https://"));
        assert!(default_model_url(NerMode::Standard).starts_with("https://"));
    }
}
