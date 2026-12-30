pub mod checksum;
pub mod ner;
pub mod patterns;

use std::collections::BTreeMap;
use std::sync::Arc;

use ner::NerBackend;
use patterns::{default_rules, PatternRule};

/// A non-overlapping sensitive span detected in a piece of text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Detection {
    pub start: usize,
    pub end: usize,
    pub rule_id: &'static str,
    pub category: &'static str,
}

/// Ordered regex + checksum detector for secrets, PII, and optional local NER.
pub struct Detector {
    rules: Vec<PatternRule>,
    ner: Option<Arc<dyn NerBackend>>,
}

impl Default for Detector {
    fn default() -> Self {
        Self::new()
    }
}

impl Detector {
    pub fn new() -> Self {
        Self {
            rules: default_rules(),
            ner: None,
        }
    }

    /// Attaches an optional local NER backend whose spans fill in what regexes miss
    /// (never overriding higher-priority regex/checksum matches).
    pub fn with_ner(mut self, ner: Arc<dyn NerBackend>) -> Self {
        self.ner = Some(ner);
        self
    }

    /// Scans `text` and returns non-overlapping detections sorted by byte offset.
    /// Higher-priority regex/checksum rules win when spans overlap with NER spans.
    pub fn scan(&self, text: &str) -> Vec<Detection> {
        let mut accepted: Vec<Detection> = Vec::new();

        for rule in &self.rules {
            for m in rule.regex.find_iter(text) {
                let start = m.start();
                let end = m.end();

                // Skip spans that overlap with a higher-priority match.
                if accepted.iter().any(|d| start < d.end && end > d.start) {
                    continue;
                }

                let matched = &text[start..end];
                if let Some(validate) = rule.validator {
                    if !validate(matched) {
                        continue;
                    }
                }

                accepted.push(Detection {
                    start,
                    end,
                    rule_id: rule.rule_id,
                    category: rule.category,
                });
            }
        }

        if let Some(ner) = &self.ner {
            for span in ner.scan(text) {
                if accepted
                    .iter()
                    .any(|d| span.start < d.end && span.end > d.start)
                {
                    continue;
                }
                accepted.push(span);
            }
        }

        accepted.sort_by_key(|d| (d.start, d.end));
        accepted
    }

    /// Convenience helper returning counts grouped by `rule_id` (zero raw content).
    pub fn count_by_rule(&self, text: &str) -> BTreeMap<&'static str, usize> {
        let mut counts = BTreeMap::new();
        for d in self.scan(text) {
            *counts.entry(d.rule_id).or_insert(0) += 1;
        }
        counts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_anthropic_fixture_entities() {
        let detector = Detector::new();
        let raw = include_str!("../../fixtures/anthropic_request.json");
        let counts = detector.count_by_rule(raw);

        assert!(counts.get("PII_EMAIL").copied().unwrap_or(0) >= 2);
        assert!(counts.get("PHI_MRN").copied().unwrap_or(0) >= 2);
        assert!(counts.get("SECRET_AWS_ACCESS_KEY").copied().unwrap_or(0) >= 1);
        assert!(counts.get("PHI_SSN").copied().unwrap_or(0) >= 2);
        assert!(counts.get("PII_PHONE").copied().unwrap_or(0) >= 1);
        assert!(counts.get("SECRET_ANTHROPIC_KEY").copied().unwrap_or(0) >= 1);
    }

    #[test]
    fn detects_openai_fixture_entities() {
        let detector = Detector::new();
        let raw = include_str!("../../fixtures/openai_request.json");
        let counts = detector.count_by_rule(raw);

        assert!(counts.get("PII_EMAIL").copied().unwrap_or(0) >= 2);
        assert!(counts.get("SECRET_OPENAI_KEY").copied().unwrap_or(0) >= 1);
        assert!(counts.get("PII_PHONE").copied().unwrap_or(0) >= 1);
        assert!(counts.get("PHI_MRN").copied().unwrap_or(0) >= 1);
        assert!(counts.get("NET_IPV4").copied().unwrap_or(0) >= 1);
        // 987-65-4321 has invalid SSN area 987 and must be rejected by checksum validation.
        assert_eq!(counts.get("PHI_SSN").copied().unwrap_or(0), 0);
    }

    #[test]
    fn returns_sorted_non_overlapping_spans() {
        let detector = Detector::new();
        let text = "key=sk-ant-api03-SYNTHETIC0000000000000000000000000000 ssn=123-45-6789 card=4242-4242-4242-4242";
        let detections = detector.scan(text);

        assert_eq!(detections.len(), 3);
        assert_eq!(detections[0].rule_id, "SECRET_ANTHROPIC_KEY");
        assert_eq!(detections[1].rule_id, "PHI_SSN");
        assert_eq!(detections[2].rule_id, "PII_CREDIT_CARD");

        for pair in detections.windows(2) {
            assert!(pair[0].end <= pair[1].start);
        }
    }

    #[test]
    fn rejects_invalid_ssn_and_luhn_candidates() {
        let detector = Detector::new();
        let text = "fake_ssn=666-00-0000 bad_card=4111-1111-1111-1112 local=127.0.0.1";
        let detections = detector.scan(text);
        assert!(detections.is_empty(), "unexpected detections: {:?}", detections);
    }
}
