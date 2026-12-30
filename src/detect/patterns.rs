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

/// Filters out common source-code assignments and trivial placeholders so normal
/// code like `API_KEY = os.environ["API_KEY"]` is not mangled.
fn is_likely_secret_assignment(matched: &str) -> bool {
    let sep_idx = matched
        .find('=')
        .or_else(|| matched.find(':'));
    let Some(idx) = sep_idx else {
        return false;
    };

    let raw_rhs = matched[idx + 1..].trim();
    let is_quoted = (raw_rhs.starts_with('"') && raw_rhs.ends_with('"') && raw_rhs.len() >= 2)
        || (raw_rhs.starts_with('\'') && raw_rhs.ends_with('\'') && raw_rhs.len() >= 2);
    let rhs = if is_quoted {
        &raw_rhs[1..raw_rhs.len() - 1]
    } else {
        raw_rhs
    }
    .trim();

    if rhs.len() < 4 {
        return false;
    }

    let lower = rhs.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "true" | "false" | "null" | "none" | "undefined" | "changeme" | "todo" | "example"
    ) {
        return false;
    }

    // Environment / config lookups in code should stay untouched.
    if !is_quoted {
        const CODE_PREFIXES: &[&str] = &[
            "os.environ",
            "os.getenv",
            "process.env",
            "std::env",
            "env::var",
            "env[",
            "env.",
            "system.getenv",
            "getenv(",
            "config.",
            "config[",
            "settings.",
            "self.",
            "this.",
            "params.",
            "req.",
            "ctx.",
            "${",
            "{{",
            "<",
        ];
        if CODE_PREFIXES.iter().any(|p| lower.starts_with(p)) {
            return false;
        }
        // Unquoted identifier-only expressions with call/index syntax are code, not secrets.
        if (rhs.contains('(') && rhs.contains(')')) || (rhs.contains('[') && rhs.contains(']')) {
            return false;
        }
    }

    true
}

/// Builds the default ordered rule set covering secrets/API keys, `.env` and
/// config assignments, database connection strings, provider tokens, and PII.
pub fn default_rules() -> Vec<PatternRule> {
    let specs: &[(&str, &str, &str, Option<ValidatorFn>)] = &[
        // --- High-confidence secrets & credentials ---
        (
            "SECRET_PRIVATE_KEY",
            "secret",
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            None,
        ),
        // Supports both `scheme://user:pass@host` and empty-user `redis://:pass@host`.
        (
            "SECRET_CONNECTION_STRING",
            "secret",
            r#"(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis(?:s)?|amqp(?:s)?)://[^\s:'"@]*:[^\s'"@]+@[^\s'"/]+(?:/[^\s'"]*)?"#,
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
            "SECRET_STRIPE_KEY",
            "secret",
            r"\b(?:sk_live|rk_live|whsec)_[A-Za-z0-9]{16,}\b",
            None,
        ),
        (
            "SECRET_SLACK_TOKEN",
            "secret",
            r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b",
            None,
        ),
        (
            "SECRET_GOOGLE_API_KEY",
            "secret",
            r"\bAIza[0-9A-Za-z_-]{35}\b",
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
            "SECRET_JWT",
            "secret",
            r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
            None,
        ),
        (
            "SECRET_BEARER_TOKEN",
            "secret",
            r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}",
            None,
        ),
        // `.env`, YAML, and JSON key/value assignments:
        // - case-insensitive (`DB_PASSWORD=`, `db_password=`, `password:`, `"password": "..."`)
        // - quoted values allow spaces and `#`
        // - unquoted values allow `#` and stop at whitespace/delimiters
        // - validator rejects code expressions like `API_KEY = os.environ["API_KEY"]`
        (
            "SECRET_ENV_ASSIGNMENT",
            "secret",
            r#"(?im)["']?\b[A-Za-z0-9_]*(?:PASSWORD|PASSWD|SECRET_KEY|SECRET|API_KEY|ACCESS_KEY|AUTH_TOKEN|ACCESS_TOKEN|REFRESH_TOKEN|GITHUB_TOKEN|PRIVATE_KEY|SIGNING_KEY|DATABASE_URL|REDIS_URL|MONGO_URI|CLIENT_SECRET|TOKEN)\b["']?\s*[:=]\s*(?:"[^"\r\n]{4,}"|'[^'\r\n]{4,}'|[^\s'",;}\r\n]{4,})"#,
            Some(is_likely_secret_assignment),
        ),
        // --- Identifiers & Government / Health IDs ---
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
