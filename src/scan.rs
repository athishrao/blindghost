//! Fast pre-session repository scanner (`blindghost scan [path]`).
//!
//! Shows which files contain secrets or PII that an AI coding agent could read
//! and that Blindghost's active rules cover. **Never prints raw secret values.**

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::detect::Detector;

const MAX_FILE_BYTES: u64 = 512 * 1024;
const SKIP_DIRS: &[&str] = &[".git", "target", "node_modules", ".venv", "__pycache__", "dist"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanFinding {
    pub path: PathBuf,
    pub line: usize,
    pub rule_id: &'static str,
}

#[derive(Debug, Default)]
pub struct ScanSummary {
    pub files_scanned: usize,
    pub findings: Vec<ScanFinding>,
    pub counts_by_rule: BTreeMap<&'static str, usize>,
}

/// Scans `root` recursively (or a single file) without printing raw values.
pub fn scan_path(root: &Path) -> ScanSummary {
    let detector = Detector::new();
    let mut summary = ScanSummary::default();
    walk(root, root, &detector, &mut summary);
    summary
}

fn walk(root: &Path, current: &Path, detector: &Detector, summary: &mut ScanSummary) {
    if current.is_file() {
        scan_file(root, current, detector, summary);
        return;
    }

    let Ok(entries) = fs::read_dir(current) else {
        return;
    };

    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();

    for path in paths {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if path.is_dir() {
            if SKIP_DIRS.contains(&name) {
                continue;
            }
            walk(root, &path, detector, summary);
        } else if path.is_file() {
            scan_file(root, &path, detector, summary);
        }
    }
}

fn scan_file(root: &Path, path: &Path, detector: &Detector, summary: &mut ScanSummary) {
    let Ok(meta) = fs::metadata(path) else {
        return;
    };
    if meta.len() == 0 || meta.len() > MAX_FILE_BYTES {
        return;
    }
    let Ok(bytes) = fs::read(path) else {
        return;
    };
    // Skip binary files containing NUL bytes.
    if bytes.contains(&0) {
        return;
    }
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return;
    };

    summary.files_scanned += 1;
    let display_path = path.strip_prefix(root).unwrap_or(path).to_path_buf();

    for d in detector.scan(text) {
        let line = text[..d.start].bytes().filter(|&b| b == b'\n').count() + 1;
        *summary.counts_by_rule.entry(d.rule_id).or_insert(0) += 1;
        summary.findings.push(ScanFinding {
            path: if display_path.as_os_str().is_empty() {
                path.to_path_buf()
            } else {
                display_path.clone()
            },
            line,
            rule_id: d.rule_id,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_finds_secrets_without_returning_raw_values() {
        let dir = std::env::temp_dir().join(format!("blindghost_scan_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join(".env"),
            "DB_PASSWORD=super_secret_pw\nAPI_KEY=os.environ[\"API_KEY\"]\n",
        )
        .unwrap();

        let summary = scan_path(&dir);
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(summary.files_scanned, 1);
        assert_eq!(summary.findings.len(), 1);
        assert_eq!(summary.findings[0].line, 1);
        assert_eq!(summary.findings[0].rule_id, "SECRET_ENV_ASSIGNMENT");
    }
}
