# Blindfold

A single-binary Rust local proxy that keeps secrets and personal data from reaching the model provider when using **Claude Code** or **Codex CLI**.

Outbound prompts, system context, tool descriptions/inputs, and metadata are replaced with session-scoped surrogates in memory (`__PHI_a1b2c3__`), and inbound SSE streams, non-streaming JSON replies, and tool calls are rehydrated before returning. Non-empty request bodies that are compressed, non-JSON, or unparseable are rejected (`415` / `400`) instead of forwarded unscanned. Empty-body requests (such as `GET`) pass through.

## Try it first: `blindfold test`

Runs synthetic probes over HTTP through a real local Blindfold proxy and checks that no secret fragments reach the mock upstream (and that normal code like `API_KEY = os.environ["API_KEY"]` is left alone):

```bash
cargo build --release
./target/release/blindfold test
```

## Usage

```bash
# Launch Claude Code through an ephemeral local proxy (vault wiped on exit)
blindfold claude

# Launch Codex CLI through an ephemeral local proxy (Responses API tested with mocks; not yet verified live with Codex CLI)
blindfold codex

# Or run the standalone proxy directly
blindfold proxy --bind 127.0.0.1:8787
```

## Limits (read before relying on this)

- **Detection is best effort.** Free-text names and street addresses are not detected.
- **The agent still has the real values locally** and in its local session transcripts.
- **Restored values can be used by tool calls**, so Blindfold does not stop a prompt-injected agent from sending them elsewhere.

## Development

```bash
cargo test --offline
cargo bench --offline
cargo build --release --offline
```


