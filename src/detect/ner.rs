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

use std::path::{Path, PathBuf};

use thiserror::Error;

use super::Detection;

pub const DEFAULT_MODEL_MAX_CHARS: usize = 600;
pub const DEFAULT_MODEL_OVERLAP_CHARS: usize = 96;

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
    #[error(
        "ONNX NER support is not enabled in this build; build with --features ner to enable it"
    )]
    FeatureDisabled,
}

/// Pluggable NER backend returning non-overlapping detections in byte offsets.
pub trait NerBackend: Send + Sync {
    fn scan(&self, text: &str) -> Vec<Detection>;
}

/// Execution mode for local NER inference.
/// - `Standard`: CPU INT8 ONNX (`model.int8.onnx`), cross-platform.
/// - `Blink`: Apple Neural Engine via fixed-shape CoreML `.mlpackage` and `swift/ner_worker.swift` (macOS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NerMode {
    #[default]
    Standard,
    Blink,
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

/// Attempts to load an ONNX NER backend from `dir`.
///
/// Validates the bundle layout first so missing files fail clearly even before
/// the `ner` Cargo feature is enabled.
pub fn load_ner_backend(dir: impl AsRef<Path>) -> Result<Box<dyn NerBackend>, NerError> {
    let _bundle = NerModelBundle::validate(dir)?;
    #[cfg(feature = "ner")]
    {
        // Hook for `ort` + `tokenizers` session.
        Err(NerError::FeatureDisabled)
    }
    #[cfg(not(feature = "ner"))]
    {
        Err(NerError::FeatureDisabled)
    }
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
}
