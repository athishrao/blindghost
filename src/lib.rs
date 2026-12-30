pub mod config;
pub mod dashboard;
pub mod detect;
pub mod egress;
pub mod model;
pub mod proxy;
pub mod scan;
pub mod scrub;
pub mod selftest;
pub mod sse;
pub mod tool_calls;
pub mod vault;
pub mod wrapper;

/// Library version reported by CLI.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_version_is_non_empty() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn synthetic_fixtures_are_valid_json() {
        let anthropic: serde_json::Value =
            serde_json::from_str(include_str!("../fixtures/anthropic_request.json"))
                .expect("anthropic_request.json must be valid JSON");
        assert!(anthropic.get("system").is_some());
        assert!(anthropic.get("messages").is_some());

        let openai: serde_json::Value =
            serde_json::from_str(include_str!("../fixtures/openai_request.json"))
                .expect("openai_request.json must be valid JSON");
        assert!(openai.get("instructions").is_some());
        assert!(openai.get("messages").is_some());
    }
}
