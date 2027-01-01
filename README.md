<p align="center">
  <img src="site/assets/mark.png" alt="Blindghost" width="160" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/rust-single%20binary-orange?logo=rust" alt="Single Rust binary">
  <img src="https://img.shields.io/badge/agents-Claude%20%7C%20Codex%20%7C%20agy-2575ff" alt="Claude Code, Codex CLI, and Antigravity CLI">
  <img src="https://img.shields.io/badge/blink%20ANE-9.8%20ms%20p50-3dd6a3?logo=apple" alt="Blink mode CoreML ANE: 9.8 ms p50">
</p>

# Blindghost

**Keep secrets local. Code with AI safely.**

Blindghost is a single-binary Rust local proxy that sits in front of **Claude Code**, **Codex CLI**, and **Antigravity CLI (`agy`)**. It replaces API keys, `.env` passwords, connection URLs, and PII with in-memory placeholders before requests leave your machine, and restores them live in streaming replies and tool calls.

Detection is best-effort, not a guarantee. See [Known Limitations](#known-limitations).

<p align="center">
  <img src="site/assets/demo.gif" alt="Blindghost demo: outbound secret scrubbing, split SSE rehydration, and tool-call egress guard" width="840" />
</p>

## Quickstart

### Homebrew (macOS & Linux)

```bash
brew tap athishrao/tap
brew install blindghost
```

### Build from source

```bash
cargo build --release
```

*(If building from source, replace `blindghost` below with `./target/release/blindghost`.)*

### Run

```bash
# Optional interactive setup (port, local NER model download, auto-open dashboard)
blindghost init

# Run your coding CLI through a local proxy (vault wiped on exit)
blindghost claude
blindghost codex
blindghost agy
# Add --open to launch the dashboard in your browser automatically

# Optional: add to ~/.zshrc so plain `claude` / `codex` (including `--resume`) always stay protected
alias claude='blindghost claude'
alias codex='blindghost codex'
# Skip the alias for one session with: command claude

# Or run standalone with the local dashboard
blindghost proxy --bind 127.0.0.1:8787
```

When running, open **`http://127.0.0.1:8787/__blindghost/`** for the local dashboard. Multiple concurrent sessions (`blindghost claude`, `codex`, `agy`) attach to the same daemon and share one unified dashboard—each with its own isolated in-memory vault wiped on exit. (If port `8787` is used by another app, Blindghost falls back to an ephemeral port and prints the URL.) It shows request counts, entities caught by rule, latency, blocked requests (**zero raw secrets logged**), and the active detector engine pill (`regex` / `blink · ANE` / `onnx · CPU`), plus live controls to **switch detector engines**, **pause/resume scrubbing**, toggle the **tool-call egress guard**, or **allowlist exact values** for the current session.

To scan a repo for secrets covered by active rules (without printing raw values) or run synthetic probes through the real proxy:

```bash
blindghost scan .
blindghost test
```

### Local NER Models (Optional)

Blindghost runs regex-only by default (0 MB, ~0.015 ms p50). To also catch free-text names, addresses, and unprefixed secrets:

```bash
# Check ANE availability, ner_worker binary, and cached models
blindghost model status

# Download the recommended model for this machine (Blink on Apple Silicon, ONNX elsewhere)
blindghost model pull
# Or explicitly:
blindghost model pull --blink
blindghost model pull --onnx

# Run using the cached model (auto-detects ANE + ner_worker for Blink mode)
blindghost claude --ner-mode blink
blindghost claude --ner-model /path/to/model --ner-mode auto
```

ONNX runs on the CPU on Apple Silicon and Linux. It is not available on Intel Macs, which have no prebuilt ONNX Runtime. It adds about 27 MB to the binary; `cargo build --release --no-default-features` leaves it out.

After downloading a default model, `model pull` also requests the repo's `config.json` from Hugging Face so the download is counted.

Models are cached in `~/.cache/blindghost/models/{blink,onnx}` (respecting `XDG_CACHE_HOME`). You can override the download URL with `--url` or `BLINDGHOST_MODEL_URL`, and verify integrity with `--sha256 <hex>`.

## Supported Agents

| Agent | Launcher | Env Var Injected | Default Upstream |
| :--- | :--- | :--- | :--- |
| **Claude Code** | `blindghost claude` | `ANTHROPIC_BASE_URL` | `https://api.anthropic.com` |
| **Codex CLI** | `blindghost codex` | `OPENAI_BASE_URL` | `https://api.openai.com` |
| **Antigravity CLI**\* | `blindghost agy` | `GOOGLE_GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com` |

\*`agy` requires `GEMINI_API_KEY` and `"modelProvider": "gemini"` in `~/.gemini/antigravity-cli/settings.json` to honor `GOOGLE_GEMINI_BASE_URL`.

## Security Model

- **Zero disk persistence:** The bidirectional surrogate vault (`__PHI_a1b2c3__`) lives strictly in memory and is dropped on exit.
- **Fail-closed on unscannable bodies:** Non-empty request bodies with `Content-Encoding`, non-JSON `Content-Type`, or invalid JSON are rejected (`415` / `400`) instead of forwarded unscanned. Empty-body requests (e.g., `GET`) pass through.
- **Live streaming & intact tool calls:** Two-layer SSE framing + sliding-window rehydration handles split tokens across chunks, interleaved blocks, non-streaming JSON replies, and JSON-escaped tool-call arguments.
- **Tool-call egress guard (on by default, toggleable in dashboard):** If a restored placeholder would land inside a risky exfiltration/encoding command (`curl`, `wget`, `nc`, `ssh`, `scp`, `base64`, `requests.*`, `fetch(`, etc.), Blindghost keeps the placeholder masked. Normal file edits and network commands without restored secrets are untouched.
- **Signed thinking blocks preserved:** Claude `thinking` and `redacted_thinking` blocks pass through byte-for-byte.
- **Optional local NER (`--ner-model <dir>`):** Supports cross-platform CPU INT8 ONNX (`model.int8.onnx`) and **Blink mode** on macOS—a fixed-shape `[1, 256]` FP16 CoreML `.mlpackage` executed on the Apple Neural Engine via `swift/ner_worker.swift`.

## Benchmarks

### Proxy & Rehydration Overhead (release build)

Measured with `cargo bench --offline`:

| Workload | p50 | p95 | p99 |
| :--- | ---: | ---: | ---: |
| `small_text_stream` (20 deltas) | 40.7 µs | 47.3 µs | 49.9 µs |
| `interleaved_blocks` (4×10 deltas) | 66.2 µs | 67.9 µs | 70.7 µs |
| `tool_call_option_a` (5 KB) | 11.2 µs | 11.5 µs | 15.2 µs |
| `tool_call_option_a` (50 KB) | 103.6 µs | 105.0 µs | 108.8 µs |
| `tool_call_option_a` (250 KB) | 468.0 µs | 480.7 µs | 489.9 µs |

### Detection Speed (Nemotron-PII, 600-char chunks)

| Mode | p50 / doc | p95 / doc | ms / 1K chars | Size |
| :--- | ---: | ---: | ---: | ---: |
| **Regex-only (default)** | **0.015 ms** | **0.058 ms** | **0.017 ms** | 0 MB |
| **Blink (`model.mlpackage`, CoreML ANE)** | **9.8 ms** | **24.7 ms** | **12.2 ms** | FP16 |
| `model.int8.onnx` (CPU) | 100.3 ms | 231.9 ms | 105.0 ms | 63 MB |

*(Blink cold ANE compilation warm-up: ~2.3 s once on startup.)*

### Fine-Tuned Model Recall (`distilbert-base-cased`, 63 MB INT8)

- **Hand-written review cases:** **9 / 9 caught**
- **Held-out built-in templates:** `SECRET` 98.0%, `PERSON` 100.0%, `ADDRESS` 85.4%
- **`data/heldout.jsonl`:** `SECRET` 72.2%, `PERSON` 88.3%, `ADDRESS` 81.9%
- **Nemotron-PII (200 docs, in-distribution †):** `api_key` 100.0%, `last_name` 100.0%, `street_address` 100.0%, `first_name` 95.6%, `password` 90.9% (**98.1% char precision / 98.1% char recall** on the 5 target labels; **≥ 87.2%** combined with regex across all 11 labels)

## Known Limitations

- **Detection is best effort.** Without a fine-tuned NER model, free-text person names, street addresses, and unprefixed secrets are not detected.
- **Local transcripts stay raw.** The coding agent reads the real values on your machine and stores them in its local session transcripts.
- **Direct shell exfiltration is out of reach.** The egress guard blocks *restored placeholders* from entering risky commands, not an agent that reads `.env` directly via `cat .env | curl ...` without using the model API. Pair with an OS sandbox and command approvals.

## Contributing

Issues and pull requests are welcome. Before opening a PR, run:

```bash
cargo test --offline
cargo build --release --offline
```

Use synthetic values in tests and bug reports—never real keys or personal data. The static site lives in `site/` and needs no build step.

## License

[MIT](LICENSE)
