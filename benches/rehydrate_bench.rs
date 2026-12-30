use std::time::{Duration, Instant};

use blindghost::sse::StreamRehydrator;
use blindghost::tool_calls::ToolCallBuffer;
use blindghost::vault::Vault;
use serde_json::json;

fn percentile(sorted: &[Duration], pct: f64) -> Duration {
    if sorted.is_empty() {
        return Duration::ZERO;
    }
    let idx = ((sorted.len() - 1) as f64 * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn report(name: &str, iterations: usize, mut samples: Vec<Duration>) {
    samples.sort();
    let p50 = percentile(&samples, 0.50);
    let p95 = percentile(&samples, 0.95);
    let p99 = percentile(&samples, 0.99);
    println!(
        "{name:<42} n={iterations:<4}  p50={:>8.1} µs  p95={:>8.1} µs  p99={:>8.1} µs",
        p50.as_secs_f64() * 1_000_000.0,
        p95.as_secs_f64() * 1_000_000.0,
        p99.as_secs_f64() * 1_000_000.0,
    );
}

fn build_tool_payload(target_bytes: usize, tok: &str) -> String {
    let chunk = format!("fn handle_row() {{ /* record {tok} */ let ok = true; }}\n");
    let repeats = (target_bytes / chunk.len()).max(1);
    let mut content = String::with_capacity(repeats * chunk.len());
    for _ in 0..repeats {
        content.push_str(&chunk);
    }
    serde_json::to_string(&json!({
        "path": "src/intake.rs",
        "content": content,
    }))
    .unwrap()
}

fn main() {
    let mut vault = Vault::with_seed(2026);
    let ssn_tok = vault.tokenize("123-45-6789");
    let mrn_tok = vault.tokenize("MRN-00482917");

    println!("Blindghost Option A Rehydration Latency Benchmark (release build)");
    println!("--------------------------------------------------------------------------------");

    // 1. Small streaming text deltas (20 SSE events per response)
    let small_sse: Vec<u8> = {
        let mut s = String::new();
        for i in 0..20 {
            let tok = if i % 2 == 0 { &ssn_tok } else { &mrn_tok };
            let ev = json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "text_delta", "text": format!("token {i} ref {tok} ") }
            });
            s.push_str(&format!("event: content_block_delta\ndata: {ev}\n\n"));
        }
        s.push_str("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n");
        s.into_bytes()
    };

    let mut samples = Vec::with_capacity(500);
    for _ in 0..500 {
        let start = Instant::now();
        let mut r = StreamRehydrator::new("bench-small");
        let mut out = r.push_chunk(&small_sse, &vault);
        out.extend_from_slice(&r.finish(&vault));
        std::hint::black_box(out);
        samples.push(start.elapsed());
    }
    report("small_text_stream (20 deltas)", 500, samples);

    // 2. Concurrent interleaved content blocks (4 blocks x 10 deltas)
    let interleaved_sse: Vec<u8> = {
        let mut s = String::new();
        for i in 0..10 {
            for b in 0..4 {
                let tok = if (i + b) % 2 == 0 { &ssn_tok } else { &mrn_tok };
                let ev = json!({
                    "type": "content_block_delta",
                    "index": b,
                    "delta": { "type": "text_delta", "text": format!("blk{b}#{i} {tok} ") }
                });
                s.push_str(&format!("event: content_block_delta\ndata: {ev}\n\n"));
            }
        }
        for b in 0..4 {
            s.push_str(&format!(
                "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{b}}}\n\n"
            ));
        }
        s.into_bytes()
    };

    let mut samples = Vec::with_capacity(300);
    for _ in 0..300 {
        let start = Instant::now();
        let mut r = StreamRehydrator::new("bench-interleaved");
        let mut out = r.push_chunk(&interleaved_sse, &vault);
        out.extend_from_slice(&r.finish(&vault));
        std::hint::black_box(out);
        samples.push(start.elapsed());
    }
    report("interleaved_blocks (4x10 deltas)", 300, samples);

    // 3. Option A large tool-call rehydration (5 KB, 50 KB, 250 KB)
    for (label, size, iters) in [
        ("tool_call_option_a (5 KB)", 5 * 1024, 300),
        ("tool_call_option_a (50 KB)", 50 * 1024, 150),
        ("tool_call_option_a (250 KB)", 250 * 1024, 60),
    ] {
        let payload = build_tool_payload(size, &ssn_tok);
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let start = Instant::now();
            let mut buf = ToolCallBuffer::new();
            for chunk in payload.as_bytes().chunks(512) {
                buf.push_fragment("bench-tool", 1, std::str::from_utf8(chunk).unwrap());
            }
            let out = buf.finish_and_rehydrate("bench-tool", 1, &vault);
            std::hint::black_box(out);
            samples.push(start.elapsed());
        }
        report(label, iters, samples);
    }
}
