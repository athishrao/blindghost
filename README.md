# Blindfold

A single-binary Rust local proxy that sits in front of AI coding CLIs (**Claude Code** and **Codex CLI** first) to intercept outbound prompts, tool outputs, and system context, replace sensitive PHI/PII/secrets with deterministic session-scoped surrogates, and transparently rehydrate real values in inbound SSE streams and tool calls—with zero disk persistence and sub-millisecond overhead.

- **Website (planned):** https://blindfold.vectorcrux.com
- **License:** MIT

## Status

Currently at **Checkpoint 5** (latency benchmark gate complete — **staying on Option A**, sub-0.5 ms p99 even on 250 KB tool calls).

## Development

```bash
cargo check
cargo test
```

## Planned CLI Usage

```bash
blindfold proxy
blindfold claude [args...]
blindfold codex [args...]
```
