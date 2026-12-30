//! Lightweight checksum and format validators to cut false positives on code,
//! hashes, and version numbers.

/// Validates a payment card candidate using the Luhn checksum.
/// Accepts digits with optional ASCII spaces or hyphens; requires 13..=19 digits
/// and rejects trivial all-same-digit sequences.
pub fn is_valid_luhn(candidate: &str) -> bool {
    let mut digits = Vec::with_capacity(20);
    for ch in candidate.chars() {
        if ch.is_ascii_digit() {
            digits.push((ch as u8) - b'0');
        } else if ch == ' ' || ch == '-' {
            continue;
        } else {
            return false;
        }
    }

    if !(13..=19).contains(&digits.len()) {
        return false;
    }

    if digits.iter().all(|&d| d == digits[0]) {
        return false;
    }

    let mut sum: u32 = 0;
    for (idx, &d) in digits.iter().rev().enumerate() {
        let mut val = d as u32;
        if idx % 2 == 1 {
            val *= 2;
            if val > 9 {
                val -= 9;
            }
        }
        sum += val;
    }

    sum % 10 == 0
}

/// Validates a US Social Security Number in `AAA-GG-SSSS` form.
/// Rejects invalid area (`000`, `666`, `900..=999`), group (`00`), and serial (`0000`).
pub fn is_valid_ssn(candidate: &str) -> bool {
    let parts: Vec<&str> = candidate.split('-').collect();
    if parts.len() != 3 {
        return false;
    }
    if parts[0].len() != 3 || parts[1].len() != 2 || parts[2].len() != 4 {
        return false;
    }
    if !parts
        .iter()
        .all(|p| p.bytes().all(|b| b.is_ascii_digit()))
    {
        return false;
    }

    let area: u16 = parts[0].parse().unwrap_or(0);
    let group: u16 = parts[1].parse().unwrap_or(0);
    let serial: u16 = parts[2].parse().unwrap_or(0);

    if area == 0 || area == 666 || (900..=999).contains(&area) {
        return false;
    }
    if group == 0 || serial == 0 {
        return false;
    }

    true
}

/// Validates a dotted-quad IPv4 address and ignores common local/unspecified
/// addresses (`0.0.0.0`, `127.0.0.1`, `255.255.255.255`) to reduce noise.
pub fn is_valid_ipv4(candidate: &str) -> bool {
    let parts: Vec<&str> = candidate.split('.').collect();
    if parts.len() != 4 {
        return false;
    }
    let mut octets = [0u8; 4];
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() || (part.len() > 1 && part.starts_with('0')) {
            return false;
        }
        match part.parse::<u8>() {
            Ok(v) => octets[i] = v,
            Err(_) => return false,
        }
    }

    !matches!(
        octets,
        [0, 0, 0, 0] | [127, 0, 0, 1] | [255, 255, 255, 255]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn luhn_accepts_valid_and_rejects_invalid() {
        assert!(is_valid_luhn("4111 1111 1111 1111"));
        assert!(is_valid_luhn("4242-4242-4242-4242"));
        assert!(!is_valid_luhn("4111 1111 1111 1112"));
        assert!(!is_valid_luhn("0000000000000000"));
        assert!(!is_valid_luhn("123456"));
    }

    #[test]
    fn ssn_rejects_invalid_ranges() {
        assert!(is_valid_ssn("123-45-6789"));
        assert!(is_valid_ssn("987-65-4321") == false); // 987 is in 900..=999
        assert!(!is_valid_ssn("000-45-6789"));
        assert!(!is_valid_ssn("666-45-6789"));
        assert!(!is_valid_ssn("123-00-6789"));
        assert!(!is_valid_ssn("123-45-0000"));
        assert!(!is_valid_ssn("123456789"));
    }

    #[test]
    fn ipv4_filters_local_and_invalid_octets() {
        assert!(is_valid_ipv4("10.24.18.92"));
        assert!(is_valid_ipv4("192.168.1.5"));
        assert!(!is_valid_ipv4("127.0.0.1"));
        assert!(!is_valid_ipv4("0.0.0.0"));
        assert!(!is_valid_ipv4("999.1.1.1"));
        assert!(!is_valid_ipv4("10.01.2.3"));
    }
}
