use regex::Regex;

use super::checksum::{is_valid_ipv4, is_valid_luhn, is_valid_ssn};

pub type ValidatorFn = fn(&str) -> bool;

/// Compiled detection rule ordered from highest specificity to lowest.
pub struct PatternRule {
    pub rule_id: &'static str,
    pub category: &'static str,
    pub regex: Regex,
    pub validator: Option<ValidatorFn>,
}

fn always_valid(_: &str) -> bool {
    true
}

/// Builds the default ordered rule set covering secrets/API keys, HIPAA/PHI
/// identifiers, and common PII.
pub fn default_rules() -> Vec<PatternRule> {
    let specs: &[(&str, &str, &str, Option<ValidatorFn>)] = &[
        // --- High-confidence secrets & credentials ---
        (
            "SECRET_PRIVATE_KEY",
            "secret",
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            None,
        ),
        (
            "SECRET_ANTHROPIC_KEY",
            "secret",
            r"\bsk-ant-[A-Za-z0-9_-]{16,}\b",
            None,
        ),
        (
            "SECRET_OPENAI_KEY",
            "secret",
            r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b",
            None,
        ),
        (
            "SECRET_AWS_ACCESS_KEY",
            "secret",
            r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
            None,
        ),
        (
            "SECRET_GITHUB_TOKEN",
            "secret",
            r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b",
            None,
        ),
        (
            "SECRET_BEARER_TOKEN",
            "secret",
            r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}",
            None,
        ),
        // --- PHI / Healthcare & Government IDs ---
        (
            "PHI_SSN",
            "phi",
            r"\b\d{3}-\d{2}-\d{4}\b",
            Some(is_valid_ssn),
        ),
        (
            "PHI_MRN",
            "phi",
            r"(?i)\bMRN[-_:\s#]?\d{6,12}\b",
            None,
        ),
        (
            "PHI_DOB",
            "phi",
            r"(?i)\b(?:DOB|date of birth)[:=\s]+(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\b",
            None,
        ),
        // --- Financial & Contact PII ---
        (
            "PII_CREDIT_CARD",
            "pii",
            r"\b(?:\d[ -]?){13,18}\d\b",
            Some(is_valid_luhn),
        ),
        (
            "PII_EMAIL",
            "pii",
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            Some(always_valid),
        ),
        (
            "PII_PHONE",
            "pii",
            r"(?:(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4})\b",
            None,
        ),
        (
            "NET_IPV4",
            "pii",
            r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
            Some(is_valid_ipv4),
        ),
    ];

    specs
        .iter()
        .map(|&(rule_id, category, pat, validator)| PatternRule {
            rule_id,
            category,
            regex: Regex::new(pat).expect("built-in regex pattern must compile"),
            validator,
        })
        .collect()
}
