//! Optional local ONNX NER detector matching `training/train.py` exports.
//!
//! Expected directory layout (`--ner-model <dir>`):
//! - `model.int8.onnx` (preferred) or `model.onnx`
//! - `tokenizer.json`
//! - `labels.json` (`["O", "B-SECRET", "I-SECRET", "B-PERSON", "I-PERSON", "B-ADDRESS", "I-ADDRESS"]`)
//!
//! The pure-Rust chunker and BIO span decoder are always compiled and tested.
//! Actual ONNX Runtime inference is wired behind the optional `ner` feature
//!.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::Detection;

pub const DEFAULT_MODEL_MAX_CHARS: usize = 600;
pub const DEFAULT_MODEL_OVERLAP_CHARS: usize = 96;
pub const DEFAULT_MODEL_MAX_TOKENS: usize = 256;

#[cfg(all(feature = "ner", not(all(target_os = "macos", target_arch = "x86_64"))))]
mod onnx;

#[derive(Debug, Error)]
pub enum NerError {
    #[error("NER model directory '{0}' does not exist")]
    MissingDir(PathBuf),
    #[error("missing required NER artifact '{0}'")]
    MissingFile(PathBuf),
    #[error("failed to read '{path}': {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("invalid labels.json: {0}")]
    InvalidLabels(String),
    #[error("invalid tokenizer.json: {0}")]
    InvalidTokenizer(String),
    #[error("Blink mode requires the 'ner_worker' binary (looked next to executable, ./bin/ner_worker, and PATH)")]
    MissingWorker,
    #[error("failed to start ner_worker: {0}")]
    WorkerSpawn(String),
    #[error("ner_worker communication error: {0}")]
    WorkerProtocol(String),
    #[error(
        "no usable NER model found in '{0}' (expected CoreML bundle for Blink mode on Apple Silicon, or model.int8.onnx for ONNX mode)"
    )]
    NoUsableModel(PathBuf),
    #[error("ONNX NER is not available in this build (it needs the `ner` feature, and is unsupported on Intel Macs)")]
    FeatureDisabled,
    #[error("ONNX Runtime error: {0}")]
    OnnxRuntime(String),
}

/// Pluggable NER backend returning non-overlapping detections in byte offsets.
pub trait NerBackend: Send + Sync {
    fn scan(&self, text: &str) -> Vec<Detection>;
}

/// Resolved execution backend for local NER inference.
/// - `Standard`: CPU INT8 ONNX (`model.int8.onnx`), cross-platform.
/// - `Blink`: Apple Neural Engine via fixed-shape CoreML `.mlpackage` and `swift/ner_worker.swift` (macOS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NerMode {
    #[default]
    Standard,
    Blink,
}

/// User-facing NER mode selection (`--ner-mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NerModeChoice {
    #[default]
    Auto,
    Blink,
    Onnx,
}

/// Returns true when running on Apple Silicon macOS (where an ANE is present).
pub fn has_apple_neural_engine() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
}

/// Searches standard locations for the compiled CoreML `ner_worker` binary.
pub fn find_ner_worker() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("ner_worker");
            if sibling.is_file() {
                return Some(sibling);
            }
            if let Some(prefix) = dir.parent() {
                let libexec = prefix.join("libexec").join("ner_worker");
                if libexec.is_file() {
                    return Some(libexec);
                }
            }
        }
    }

    let local = PathBuf::from("bin").join("ner_worker");
    if local.is_file() {
        return Some(local);
    }

    if let Ok(path_var) = std::env::var("PATH") {
        for entry in std::env::split_paths(&path_var) {
            let candidate = entry.join("ner_worker");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

/// Picks the best available `NerMode` for `dir` given the user's `choice`.
///
/// In `Auto` mode, Blink (CoreML ANE) is selected when running on Apple Silicon,
/// the `ner_worker` helper binary is available, and `dir` contains a valid Blink
/// bundle. Otherwise it falls back to `Standard` (CPU ONNX).
pub fn resolve_ner_mode(dir: &Path, choice: NerModeChoice) -> Result<NerMode, NerError> {
    resolve_ner_mode_with_caps(
        dir,
        choice,
        has_apple_neural_engine(),
        find_ner_worker().is_some(),
    )
}

fn resolve_ner_mode_with_caps(
    dir: &Path,
    choice: NerModeChoice,
    has_ane: bool,
    has_worker: bool,
) -> Result<NerMode, NerError> {
    if !dir.is_dir() {
        return Err(NerError::MissingDir(dir.to_path_buf()));
    }

    match choice {
        NerModeChoice::Blink => {
            NerModelBundle::validate_for_mode(dir, NerMode::Blink)?;
            if !has_worker {
                return Err(NerError::MissingWorker);
            }
            Ok(NerMode::Blink)
        }
        NerModeChoice::Onnx => {
            NerModelBundle::validate_for_mode(dir, NerMode::Standard)?;
            Ok(NerMode::Standard)
        }
        NerModeChoice::Auto => {
            if has_ane
                && has_worker
                && NerModelBundle::validate_for_mode(dir, NerMode::Blink).is_ok()
            {
                return Ok(NerMode::Blink);
            }
            if NerModelBundle::validate_for_mode(dir, NerMode::Standard).is_ok() {
                return Ok(NerMode::Standard);
            }
            Err(NerError::NoUsableModel(dir.to_path_buf()))
        }
    }
}

/// Validated metadata for a `training/train.py` export directory.
#[derive(Debug, Clone)]
pub struct NerModelBundle {
    pub dir: PathBuf,
    pub model_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub labels: Vec<String>,
    pub mode: NerMode,
}

impl NerModelBundle {
    /// Verifies that `<dir>` contains the expected model for `Standard` mode
    /// (`model.int8.onnx` or `model.onnx`), `tokenizer.json`, and `labels.json`.
    pub fn validate(dir: impl AsRef<Path>) -> Result<Self, NerError> {
        Self::validate_for_mode(dir, NerMode::Standard)
    }

    /// Verifies `<dir>` for the requested `NerMode` (`Standard` or `Blink`).
    pub fn validate_for_mode(dir: impl AsRef<Path>, mode: NerMode) -> Result<Self, NerError> {
        let dir = dir.as_ref().to_path_buf();
        if !dir.is_dir() {
            return Err(NerError::MissingDir(dir));
        }

        let model_path = match mode {
            NerMode::Standard => {
                let int8 = dir.join("model.int8.onnx");
                let fp32 = dir.join("model.onnx");
                if int8.is_file() {
                    int8
                } else if fp32.is_file() {
                    fp32
                } else {
                    return Err(NerError::MissingFile(int8));
                }
            }
            NerMode::Blink => {
                let mlmodelc = dir.join("model.mlmodelc");
                let mlpackage = dir.join("model.mlpackage");
                if mlmodelc.exists() {
                    mlmodelc
                } else if mlpackage.exists() {
                    mlpackage
                } else {
                    return Err(NerError::MissingFile(mlpackage));
                }
            }
        };

        let tokenizer_path = dir.join("tokenizer.json");
        if !tokenizer_path.is_file() {
            return Err(NerError::MissingFile(tokenizer_path));
        }

        let labels_path = dir.join("labels.json");
        if !labels_path.is_file() {
            return Err(NerError::MissingFile(labels_path));
        }

        let raw_labels = std::fs::read_to_string(&labels_path).map_err(|source| NerError::Io {
            path: labels_path.clone(),
            source,
        })?;
        let labels: Vec<String> =
            serde_json::from_str(&raw_labels).map_err(|e| NerError::InvalidLabels(e.to_string()))?;
        if labels.is_empty() || labels[0] != "O" {
            return Err(NerError::InvalidLabels(
                "labels.json must be non-empty and start with \"O\"".to_string(),
            ));
        }

        Ok(Self {
            dir,
            model_path,
            tokenizer_path,
            labels,
            mode,
        })
    }
}

/// Attempts to load the best available NER backend from `dir` using `Auto` mode.
pub fn load_ner_backend(dir: impl AsRef<Path>) -> Result<(Box<dyn NerBackend>, NerMode), NerError> {
    load_ner_backend_with_mode(dir, NerModeChoice::Auto)
}

/// Attempts to load an NER backend from `dir` using the requested `NerModeChoice`.
///
/// In `Blink` mode, spawns the persistent `ner_worker` stdio process (CoreML ANE).
/// In `Standard` (ONNX) mode, runs ONNX Runtime in-process.
pub fn load_ner_backend_with_mode(
    dir: impl AsRef<Path>,
    choice: NerModeChoice,
) -> Result<(Box<dyn NerBackend>, NerMode), NerError> {
    let dir = dir.as_ref();
    let mode = resolve_ner_mode(dir, choice)?;
    let bundle = NerModelBundle::validate_for_mode(dir, mode)?;

    match mode {
        NerMode::Blink => {
            let worker_path = find_ner_worker().ok_or(NerError::MissingWorker)?;
            let backend = BlinkNerBackend::spawn(&worker_path, &bundle)?;
            Ok((Box::new(backend), NerMode::Blink))
        }
        NerMode::Standard => {
            // Intel Macs have no prebuilt ONNX Runtime, so they are left out.
            #[cfg(all(feature = "ner", not(all(target_os = "macos", target_arch = "x86_64"))))]
            {
                let backend = onnx::OnnxNerBackend::load(&bundle)?;
                Ok((Box::new(backend), NerMode::Standard))
            }
            #[cfg(not(all(feature = "ner", not(all(target_os = "macos", target_arch = "x86_64")))))]
            {
                let _ = bundle;
                Err(NerError::FeatureDisabled)
            }
        }
    }
}

#[derive(Serialize)]
struct WorkerRequest {
    input_ids: Vec<i64>,
    attention_mask: Vec<i64>,
}

#[derive(Deserialize)]
struct WorkerResponse {
    pred_ids: Vec<usize>,
}

struct BlinkWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl BlinkWorker {
    fn spawn(worker_path: &Path, model_path: &Path) -> Result<Self, NerError> {
        let mut child = Command::new(worker_path)
            .arg(model_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| NerError::WorkerSpawn(format!("{}: {e}", worker_path.display())))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| NerError::WorkerSpawn("failed to open worker stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| NerError::WorkerSpawn("failed to open worker stdout".to_string()))?;

        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    fn predict(&mut self, input_ids: Vec<i64>, attention_mask: Vec<i64>) -> Result<Vec<usize>, NerError> {
        let req = WorkerRequest {
            input_ids,
            attention_mask,
        };
        let mut line = serde_json::to_string(&req)
            .map_err(|e| NerError::WorkerProtocol(e.to_string()))?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.flush())
            .map_err(|e| NerError::WorkerProtocol(format!("write failed: {e}")))?;

        let mut resp_line = String::new();
        let n = self
            .stdout
            .read_line(&mut resp_line)
            .map_err(|e| NerError::WorkerProtocol(format!("read failed: {e}")))?;
        if n == 0 {
            return Err(NerError::WorkerProtocol("worker exited unexpectedly".to_string()));
        }
        let resp: WorkerResponse = serde_json::from_str(&resp_line)
            .map_err(|e| NerError::WorkerProtocol(format!("invalid response json: {e}")))?;
        Ok(resp.pred_ids)
    }
}

impl Drop for BlinkWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// CoreML ANE backend communicating with the persistent `swift/ner_worker.swift` process.
pub struct BlinkNerBackend {
    tokenizer: WordPieceTokenizer,
    labels: Vec<String>,
    worker: Mutex<BlinkWorker>,
}

impl BlinkNerBackend {
    pub fn spawn(worker_path: &Path, bundle: &NerModelBundle) -> Result<Self, NerError> {
        let tokenizer = WordPieceTokenizer::from_file(&bundle.tokenizer_path)?;
        let worker = BlinkWorker::spawn(worker_path, &bundle.model_path)?;
        Ok(Self {
            tokenizer,
            labels: bundle.labels.clone(),
            worker: Mutex::new(worker),
        })
    }
}

impl NerBackend for BlinkNerBackend {
    fn scan(&self, text: &str) -> Vec<Detection> {
        scan_chunks(text, &self.tokenizer, &self.labels, |chunk| {
            let mut worker = self
                .worker
                .lock()
                .map_err(|e| NerError::WorkerProtocol(e.to_string()))?;
            worker.predict(chunk.input_ids.clone(), chunk.attention_mask.clone())
        })
    }
}

/// Runs `predict` over overlapping chunks of `text` and merges the labelled spans.
fn scan_chunks(
    text: &str,
    tokenizer: &WordPieceTokenizer,
    labels: &[String],
    mut predict: impl FnMut(&EncodedChunk) -> Result<Vec<usize>, NerError>,
) -> Vec<Detection> {
    if text.is_empty() {
        return Vec::new();
    }
    let ranges = chunk_text_ranges(text, DEFAULT_MODEL_MAX_CHARS, DEFAULT_MODEL_OVERLAP_CHARS);
    let mut all_spans: Vec<Detection> = Vec::new();

    for (chunk_start, chunk_end) in ranges {
        let chunk = &text[chunk_start..chunk_end];
        let encoded = tokenizer.encode(chunk, DEFAULT_MODEL_MAX_TOKENS);
        let pred_ids = match predict(&encoded) {
            Ok(preds) => preds,
            Err(err) => {
                tracing::warn!("NER inference error: {err}");
                continue;
            }
        };

        for mut span in decode_bio_spans(chunk, labels, &encoded.offsets, &pred_ids) {
            span.start += chunk_start;
            span.end += chunk_start;
            if all_spans
                .iter()
                .any(|d| span.start < d.end && span.end > d.start)
            {
                continue;
            }
            all_spans.push(span);
        }
    }

    all_spans.sort_by_key(|d| (d.start, d.end));
    all_spans
}

struct EncodedChunk {
    input_ids: Vec<i64>,
    attention_mask: Vec<i64>,
    offsets: Vec<(usize, usize)>,
}

/// Minimal pure-Rust WordPiece tokenizer matching `distilbert-base-cased` `tokenizer.json`.
pub struct WordPieceTokenizer {
    vocab: HashMap<String, i64>,
    unk_id: i64,
    cls_id: i64,
    sep_id: i64,
    continuing_prefix: String,
    max_input_chars_per_word: usize,
    lowercase: bool,
}

impl WordPieceTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, NerError> {
        let raw = std::fs::read_to_string(path).map_err(|source| NerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let val: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| NerError::InvalidTokenizer(e.to_string()))?;

        let lowercase = val
            .get("normalizer")
            .and_then(|n| n.get("lowercase"))
            .and_then(|b| b.as_bool())
            .unwrap_or(false);

        let model = val
            .get("model")
            .ok_or_else(|| NerError::InvalidTokenizer("missing 'model' object".to_string()))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| NerError::InvalidTokenizer("missing 'model.vocab' map".to_string()))?;

        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        for (tok, id_val) in vocab_obj {
            if let Some(id) = id_val.as_i64() {
                vocab.insert(tok.clone(), id);
            }
        }

        let unk_tok = model
            .get("unk_token")
            .and_then(|v| v.as_str())
            .unwrap_or("[UNK]");
        let unk_id = *vocab
            .get(unk_tok)
            .ok_or_else(|| NerError::InvalidTokenizer(format!("missing unk token '{unk_tok}'")))?;
        let cls_id = *vocab.get("[CLS]").unwrap_or(&101);
        let sep_id = *vocab.get("[SEP]").unwrap_or(&102);

        let continuing_prefix = model
            .get("continuing_subword_prefix")
            .and_then(|v| v.as_str())
            .unwrap_or("##")
            .to_string();
        let max_input_chars_per_word = model
            .get("max_input_chars_per_word")
            .and_then(|v| v.as_u64())
            .unwrap_or(100) as usize;

        Ok(Self {
            vocab,
            unk_id,
            cls_id,
            sep_id,
            continuing_prefix,
            max_input_chars_per_word,
            lowercase,
        })
    }

    fn encode(&self, text: &str, max_len: usize) -> EncodedChunk {
        let mut input_ids = vec![self.cls_id];
        let mut offsets = vec![(0usize, 0usize)];
        let content_limit = max_len.saturating_sub(2);

        'outer: for (word_start, word_end) in bert_pretokenize(text) {
            if input_ids.len() - 1 >= content_limit {
                break;
            }
            let raw_word = &text[word_start..word_end];
            if raw_word.chars().count() > self.max_input_chars_per_word {
                input_ids.push(self.unk_id);
                offsets.push((word_start, word_end));
                continue;
            }

            let word_owned;
            let word = if self.lowercase {
                word_owned = raw_word.to_lowercase();
                word_owned.as_str()
            } else {
                raw_word
            };

            let mut sub_tokens: Vec<(i64, usize, usize)> = Vec::new();
            let mut start = 0;
            let mut is_bad = false;

            while start < word.len() {
                let mut end = word.len();
                let mut cur_id = None;
                while start < end {
                    let slice = &word[start..end];
                    let candidate = if start > 0 {
                        format!("{}{}", self.continuing_prefix, slice)
                    } else {
                        slice.to_string()
                    };
                    if let Some(&id) = self.vocab.get(&candidate) {
                        cur_id = Some(id);
                        break;
                    }
                    // Step back one UTF-8 character.
                    let prev_char_len = word[start..end]
                        .chars()
                        .next_back()
                        .map(|c| c.len_utf8())
                        .unwrap_or(1);
                    end -= prev_char_len;
                }
                match cur_id {
                    Some(id) => {
                        let abs_start = if self.lowercase {
                            word_start
                        } else {
                            word_start + start
                        };
                        let abs_end = if self.lowercase {
                            word_end
                        } else {
                            word_start + end
                        };
                        sub_tokens.push((id, abs_start, abs_end));
                        start = end;
                    }
                    None => {
                        is_bad = true;
                        break;
                    }
                }
            }

            if is_bad {
                input_ids.push(self.unk_id);
                offsets.push((word_start, word_end));
            } else {
                for (id, s, e) in sub_tokens {
                    if input_ids.len() - 1 >= content_limit {
                        break 'outer;
                    }
                    input_ids.push(id);
                    offsets.push((s, e));
                }
            }
        }

        input_ids.push(self.sep_id);
        offsets.push((0, 0));
        let attention_mask = vec![1i64; input_ids.len()];
        EncodedChunk {
            input_ids,
            attention_mask,
            offsets,
        }
    }
}

fn is_bert_punctuation(c: char) -> bool {
    let cp = c as u32;
    (33..=47).contains(&cp)
        || (58..=64).contains(&cp)
        || (91..=96).contains(&cp)
        || (123..=126).contains(&cp)
        || (!c.is_alphanumeric() && !c.is_whitespace())
}

fn bert_pretokenize(text: &str) -> Vec<(usize, usize)> {
    let mut tokens = Vec::new();
    let mut word_start: Option<usize> = None;

    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if let Some(s) = word_start.take() {
                tokens.push((s, idx));
            }
        } else if is_bert_punctuation(ch) {
            if let Some(s) = word_start.take() {
                tokens.push((s, idx));
            }
            tokens.push((idx, idx + ch.len_utf8()));
        } else if word_start.is_none() {
            word_start = Some(idx);
        }
    }
    if let Some(s) = word_start.take() {
        tokens.push((s, text.len()));
    }
    tokens
}

/// Splits `text` into UTF-8-safe overlapping byte ranges so entities past the
/// model's 256-token window are not silently skipped.
pub fn chunk_text_ranges(
    text: &str,
    max_chars: usize,
    overlap_chars: usize,
) -> Vec<(usize, usize)> {
    if text.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    if chars.len() <= max_chars {
        return vec![(0, text.len())];
    }

    let step = max_chars.saturating_sub(overlap_chars).max(1);
    let mut ranges = Vec::new();
    let mut start_char = 0;

    while start_char < chars.len() {
        let end_char = (start_char + max_chars).min(chars.len());
        let start_byte = chars[start_char].0;
        let end_byte = if end_char == chars.len() {
            text.len()
        } else {
            chars[end_char].0
        };
        ranges.push((start_byte, end_byte));
        if end_char == chars.len() {
            break;
        }
        start_char += step;
    }

    ranges
}

/// Decodes token-level BIO predictions and `(start, end)` byte offsets into
/// merged, non-overlapping `Detection` spans.
pub fn decode_bio_spans(
    text: &str,
    labels: &[String],
    offsets: &[(usize, usize)],
    pred_ids: &[usize],
) -> Vec<Detection> {
    let mut out = Vec::new();
    let mut current: Option<(&'static str, &'static str, usize, usize)> = None;

    for (&(start, end), &label_id) in offsets.iter().zip(pred_ids.iter()) {
        // Special / padding tokens have empty offsets.
        if start == end || end > text.len() {
            if let Some((rule_id, category, s, e)) = current.take() {
                push_trimmed_span(&mut out, text, s, e, rule_id, category);
            }
            continue;
        }

        let label = labels.get(label_id).map(String::as_str).unwrap_or("O");
        if label == "O" {
            if let Some((rule_id, category, s, e)) = current.take() {
                push_trimmed_span(&mut out, text, s, e, rule_id, category);
            }
            continue;
        }

        let (prefix, kind) = match label.split_once('-') {
            Some((p, k)) => (p, k),
            None => continue,
        };
        let Some((rule_id, category)) = map_label_kind(kind) else {
            continue;
        };

        match (prefix, current) {
            ("I", Some((cur_rule, cur_cat, cur_start, _))) if cur_rule == rule_id => {
                current = Some((cur_rule, cur_cat, cur_start, end));
            }
            _ => {
                if let Some((cur_rule, cur_cat, cur_start, cur_end)) = current.take() {
                    push_trimmed_span(&mut out, text, cur_start, cur_end, cur_rule, cur_cat);
                }
                current = Some((rule_id, category, start, end));
            }
        }
    }

    if let Some((rule_id, category, s, e)) = current.take() {
        push_trimmed_span(&mut out, text, s, e, rule_id, category);
    }

    out
}

fn push_trimmed_span(
    out: &mut Vec<Detection>,
    text: &str,
    mut start: usize,
    mut end: usize,
    rule_id: &'static str,
    category: &'static str,
) {
    if start >= end || end > text.len() {
        return;
    }
    let slice = &text[start..end];
    let leading = slice.len() - slice.trim_start().len();
    let trailing = slice.len() - slice.trim_end().len();
    start += leading;
    end -= trailing;
    if start < end {
        out.push(Detection {
            start,
            end,
            rule_id,
            category,
        });
    }
}

fn map_label_kind(kind: &str) -> Option<(&'static str, &'static str)> {
    match kind {
        "SECRET" => Some(("NER_SECRET", "secret")),
        "PERSON" => Some(("NER_PERSON", "pii")),
        "ADDRESS" => Some(("NER_ADDRESS", "pii")),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_labels() -> Vec<String> {
        [
            "O",
            "B-SECRET",
            "I-SECRET",
            "B-PERSON",
            "I-PERSON",
            "B-ADDRESS",
            "I-ADDRESS",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    }

    #[test]
    fn decodes_bio_spans_for_person_and_address() {
        let text = "Patient Elena Vance lives at 742 Evergreen Terrace.";
        let labels = default_labels();
        let offsets = [
            (0, 0),   // [CLS]
            (0, 7),   // Patient
            (8, 13),  // Elena
            (14, 19), // Vance
            (20, 25), // lives
            (26, 28), // at
            (29, 32), // 742
            (33, 42), // Evergreen
            (43, 50), // Terrace
            (50, 51), // .
            (0, 0),   // [SEP]
        ];
        let preds = [0, 0, 3, 4, 0, 0, 5, 6, 6, 0, 0];

        let spans = decode_bio_spans(text, &labels, &offsets, &preds);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].rule_id, "NER_PERSON");
        assert_eq!(&text[spans[0].start..spans[0].end], "Elena Vance");
        assert_eq!(spans[1].rule_id, "NER_ADDRESS");
        assert_eq!(
            &text[spans[1].start..spans[1].end],
            "742 Evergreen Terrace"
        );
    }

    #[test]
    fn chunk_text_ranges_handles_multibyte_and_overlap() {
        let text = "café ".repeat(30); // 150 chars, multi-byte
        let ranges = chunk_text_ranges(&text, 60, 10);
        assert!(ranges.len() >= 3);
        assert_eq!(ranges.first().unwrap().0, 0);
        assert_eq!(ranges.last().unwrap().1, text.len());
        for &(s, e) in &ranges {
            assert!(text.is_char_boundary(s));
            assert!(text.is_char_boundary(e));
            assert!(s < e);
        }
    }

    #[test]
    fn bundle_validate_reports_missing_dir() {
        let err = NerModelBundle::validate("/tmp/definitely-not-a-blindghost-model-dir").unwrap_err();
        assert!(matches!(err, NerError::MissingDir(_)));
    }

    #[test]
    fn wordpiece_tokenizer_encodes_subwords_and_offsets() {
        let dir = std::env::temp_dir().join(format!("bg-wp-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let tok_path = dir.join("tokenizer.json");
        let json = serde_json::json!({
            "normalizer": { "lowercase": false },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {
                    "[PAD]": 0,
                    "[UNK]": 100,
                    "[CLS]": 101,
                    "[SEP]": 102,
                    "Elena": 10,
                    "Van": 11,
                    "##ce": 12,
                    ".": 13
                }
            }
        });
        std::fs::write(&tok_path, json.to_string()).unwrap();

        let tok = WordPieceTokenizer::from_file(&tok_path).unwrap();
        let text = "Elena Vance.";
        let enc = tok.encode(text, 16);
        assert_eq!(enc.input_ids, vec![101, 10, 11, 12, 13, 102]);
        assert_eq!(enc.attention_mask, vec![1, 1, 1, 1, 1, 1]);
        assert_eq!(&text[enc.offsets[1].0..enc.offsets[1].1], "Elena");
        assert_eq!(&text[enc.offsets[2].0..enc.offsets[2].1], "Van");
        assert_eq!(&text[enc.offsets[3].0..enc.offsets[3].1], "ce");
        assert_eq!(&text[enc.offsets[4].0..enc.offsets[4].1], ".");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_ner_mode_prefers_blink_on_ane_and_falls_back_to_onnx() {
        let dir = std::env::temp_dir().join(format!("bg-mode-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("model.mlpackage")).unwrap();
        std::fs::write(dir.join("model.int8.onnx"), b"fake").unwrap();
        std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(dir.join("labels.json"), br#"["O","B-PERSON"]"#).unwrap();

        assert_eq!(
            resolve_ner_mode_with_caps(&dir, NerModeChoice::Auto, true, true).unwrap(),
            NerMode::Blink
        );
        assert_eq!(
            resolve_ner_mode_with_caps(&dir, NerModeChoice::Auto, false, true).unwrap(),
            NerMode::Standard
        );
        assert_eq!(
            resolve_ner_mode_with_caps(&dir, NerModeChoice::Auto, true, false).unwrap(),
            NerMode::Standard
        );
        assert_eq!(
            resolve_ner_mode_with_caps(&dir, NerModeChoice::Onnx, true, true).unwrap(),
            NerMode::Standard
        );
        assert!(matches!(
            resolve_ner_mode_with_caps(&dir, NerModeChoice::Blink, true, false),
            Err(NerError::MissingWorker)
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
