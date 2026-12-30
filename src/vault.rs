//! In-memory, session-scoped bidirectional surrogate vault.
//!
//! Never writes sensitive data to disk. When a value appears multiple times in
//! a session, the exact same surrogate is returned to preserve referential integrity.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SURROGATE_PREFIX: &str = "__PHI_";
pub const SURROGATE_SUFFIX: &str = "__";
pub const SURROGATE_HEX_LEN: usize = 6;
pub const SURROGATE_TOTAL_LEN: usize =
    SURROGATE_PREFIX.len() + SURROGATE_HEX_LEN + SURROGATE_SUFFIX.len();

#[derive(Debug)]
pub struct Vault {
    forward: HashMap<String, String>,
    reverse: HashMap<String, String>,
    seed: u64,
    counter: u64,
}

impl Default for Vault {
    fn default() -> Self {
        Self::new()
    }
}

impl Vault {
    /// Creates a new vault with a fresh per-session seed.
    pub fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e37_79b9_7f4a_7c15);
        let addr = (&nanos as *const u64) as usize as u64;
        Self::with_seed(nanos ^ addr.rotate_left(17))
    }

    /// Creates a vault with an explicit seed (useful for deterministic tests).
    pub fn with_seed(seed: u64) -> Self {
        Self {
            forward: HashMap::new(),
            reverse: HashMap::new(),
            seed,
            counter: 0,
        }
    }

    /// Returns the existing surrogate for `original` or mints a new collision-safe one.
    pub fn tokenize(&mut self, original: &str) -> String {
        if let Some(existing) = self.forward.get(original) {
            return existing.clone();
        }

        let surrogate = self.next_unique_surrogate(original);
        self.forward.insert(original.to_string(), surrogate.clone());
        self.reverse.insert(surrogate.clone(), original.to_string());
        surrogate
    }

    /// Looks up the original value for a complete surrogate token.
    pub fn rehydrate(&self, surrogate: &str) -> Option<&str> {
        self.reverse.get(surrogate).map(String::as_str)
    }

    /// Replaces all known surrogate tokens in `text` with their original values.
    pub fn replace_surrogates(&self, text: &str) -> String {
        if self.reverse.is_empty() || !text.contains(SURROGATE_PREFIX) {
            return text.to_string();
        }

        let mut out = String::with_capacity(text.len());
        let mut cursor = 0;

        while let Some(rel) = text[cursor..].find(SURROGATE_PREFIX) {
            let start = cursor + rel;
            out.push_str(&text[cursor..start]);

            if start + SURROGATE_TOTAL_LEN <= text.len() {
                let candidate = &text[start..start + SURROGATE_TOTAL_LEN];
                if let Some(original) = self.reverse.get(candidate) {
                    out.push_str(original);
                    cursor = start + SURROGATE_TOTAL_LEN;
                    continue;
                }
            }

            // Not a known surrogate; emit prefix byte and continue scanning.
            out.push_str(SURROGATE_PREFIX);
            cursor = start + SURROGATE_PREFIX.len();
        }

        out.push_str(&text[cursor..]);
        out
    }

    pub fn len(&self) -> usize {
        self.forward.len()
    }

    pub fn is_empty(&self) -> bool {
        self.forward.is_empty()
    }

    /// Clears all in-memory mappings and releases heap allocations.
    pub fn clear(&mut self) {
        self.forward.clear();
        self.forward.shrink_to_fit();
        self.reverse.clear();
        self.reverse.shrink_to_fit();
    }

    fn next_unique_surrogate(&mut self, original: &str) -> String {
        loop {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            self.seed.hash(&mut hasher);
            self.counter.hash(&mut hasher);
            original.hash(&mut hasher);
            let hash = hasher.finish();
            self.counter = self.counter.wrapping_add(1);

            let hex = hash & 0x00ff_ffff;
            let candidate = format!("{SURROGATE_PREFIX}{hex:06x}{SURROGATE_SUFFIX}");
            if !self.reverse.contains_key(&candidate) {
                return candidate;
            }
        }
    }
}

impl Drop for Vault {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Returns true if `s` has the exact format `__PHI_[a-f0-9]{6}__`.
pub fn is_surrogate_format(s: &str) -> bool {
    if s.len() != SURROGATE_TOTAL_LEN {
        return false;
    }
    if !s.starts_with(SURROGATE_PREFIX) || !s.ends_with(SURROGATE_SUFFIX) {
        return false;
    }
    let hex_part = &s[SURROGATE_PREFIX.len()..s.len() - SURROGATE_SUFFIX.len()];
    hex_part
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuses_same_surrogate_for_repeated_value() {
        let mut vault = Vault::with_seed(42);
        let t1 = vault.tokenize("123-45-6789");
        let t2 = vault.tokenize("123-45-6789");
        let t3 = vault.tokenize("MRN-00482917");

        assert_eq!(t1, t2);
        assert_ne!(t1, t3);
        assert!(is_surrogate_format(&t1));
        assert!(is_surrogate_format(&t3));
        assert_eq!(vault.rehydrate(&t1), Some("123-45-6789"));
        assert_eq!(vault.rehydrate(&t3), Some("MRN-00482917"));
        assert_eq!(vault.len(), 2);
    }

    #[test]
    fn avoids_collision_when_surrogate_already_exists() {
        let mut vault = Vault::with_seed(7);
        let first = vault.tokenize("secret-a");
        // Force a collision check by reserving the next generated token for a dummy key.
        let mut peek = Vault::with_seed(7);
        let _ = peek.tokenize("secret-a");
        let colliding = peek.tokenize("secret-b");
        vault.reverse.insert(colliding.clone(), "occupied".to_string());

        let second = vault.tokenize("secret-b");
        assert_ne!(second, first);
        assert_ne!(second, colliding);
        assert!(is_surrogate_format(&second));
        assert_eq!(vault.rehydrate(&second), Some("secret-b"));
    }

    #[test]
    fn replace_surrogates_restores_known_and_preserves_unknown() {
        let mut vault = Vault::with_seed(99);
        let tok = vault.tokenize("alice@example.test");
        let text = format!("email={tok}, unknown=__PHI_deadbe__");
        assert_eq!(
            vault.replace_surrogates(&text),
            "email=alice@example.test, unknown=__PHI_deadbe__"
        );
    }

    #[test]
    fn clear_removes_all_entries() {
        let mut vault = Vault::with_seed(1);
        let tok = vault.tokenize("123-45-6789");
        assert!(!vault.is_empty());
        vault.clear();
        assert!(vault.is_empty());
        assert_eq!(vault.rehydrate(&tok), None);
    }
}
