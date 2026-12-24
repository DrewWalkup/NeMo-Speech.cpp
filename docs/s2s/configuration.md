# VoiceChat configuration

The realtime server loads one process-level VoiceChat runtime from a converted
model-version directory. `s2s.model_dir` enables the runtime automatically;
`s2s.enabled` can override automatic detection.

## Common settings

| Key | Default | Description |
|---|---:|---|
| `s2s.enabled` | `auto` | Enablement policy: `auto`, `true`, or `false` |
| `s2s.model_dir` | empty | Converted model-version directory |
| `s2s.max_streams` | `32` | Maximum number of resident conversation states |
| `s2s.verbose` | `false` | Emit detailed GGML and llama.cpp diagnostics |

`nemo-speech serve` also accepts `--s2s-model-dir` and
`--s2s-max-streams` as aliases.

```yaml
s2s:
  enabled: auto
  model_dir: /models/NVIDIA-NemotronLabs-VoiceChat-11B-GGUF
  max_streams: 32
  verbose: false
```

```bash
nemo-speech serve --config config/voicechat.yaml
```

`s2s.max_streams` is a state-reservation ceiling, not a throughput target,
and doubles as the server's only concurrent-session admission control.
Incoming requests are batched dynamically and per-stream state stays
isolated, but the dynamic batcher schedules all admitted streams together
without shedding load, so past this ceiling every admitted session's
generation slows down (see `S2S_BATCH_QUEUE_DELAY_US` below). The WebSocket
handshake always succeeds, but a session past the limit gets an `error`
event on its first `session.update` or audio chunk (`code:
inference_error`, message `"maximum concurrent streams reached"`) and is
force-closed; already-admitted sessions are unaffected. Set
`s2s.max_streams` to the largest concurrency that still generates audio at
real-time pace for your GPU and model, not just what fits in memory.

When `nemo-speech serve` chooses its default HTTP worker count, it reserves
enough workers for the configured VoiceChat stream ceiling. An explicitly set
`http.threads` value remains authoritative; it should be at least the intended
number of simultaneous WebSocket sessions.

## Realtime WebSocket settings

These settings apply to `nemo-speech serve`:

| Key | Default | Description |
|---|---:|---|
| `s2s.max_session_seconds` | `300` | Maximum cumulative input-audio duration per session |
| `s2s.max_pending_function_responses` | `64` | Maximum queued tool responses per session |
| `s2s.output_text_events` | `false` | Also emit legacy `response.output_text.*` events |

The listener's `http.api-key`, upload limit, read timeout, write timeout, and
TLS settings apply to VoiceChat sockets. Never put the configured, long-lived
API key in a URL or the `api_key` query parameter, where logs and browser
history can expose it. Header-capable clients should send
`Authorization: Bearer <key>`. Browser clients should obtain a short-lived,
scope-limited token from a trusted backend instead of receiving the configured
server key.

## Per-session text sampling

This fork advertises `session.capabilities.text_sampling: true` in `session.created`.
Check that flag before relying on this extension: other servers may echo unknown
fields without applying them. Send overrides in `session.update` **before the
first audio frame**. No model reload is needed.

```json
{
  "type": "session.update",
  "session": {
    "sampling": {
      "temperature": 0.55,
      "top_p": 0.9,
      "repetition_penalty": 1.05,
      "seed": 42
    }
  }
}
```

| Key | Allowed override | Default |
|---|---|---|
| `temperature` | 0 (greedy) or 0.001–5 | `LLM_TEMPERATURE` or 0 |
| `top_p` | positive float32 ≤ 1 | `LLM_TOP_P` or 1 |
| `repetition_penalty` | 0.01–10; 1 disables the penalty | `LLM_REPETITION_PENALTY` or 1 |
| `seed` | integer 0–4294967295, including zero | randomly chosen per stream |

Read `session.sampling` in `session.updated` for the four effective values,
including the realized seed. Floating-point values are reported at runtime
precision. Omitted sampling fields retain their previous values. Unknown keys,
invalid values or updates after audio starts produce an `error` without
applying the requested change. A sampling-only update preserves prompt and tools.

The reference decoder still returns greedy results at temperature 1 when
`top_p` and `repetition_penalty` are both 1. Penalties span the stream's text
history, excluding PAD/BOS/EOS. A seed controls linguistic draws only: it does
not seed tool acknowledgments, EAR-TTS or guarantee bitwise GPU reproducibility.
Use a nonzero `S2S_TTS_SEED` at startup to fix the separate acoustic noise stream.

To verify support on a running server, use a free stream and the existing
conformance test (requires Python `websockets`):

```bash
python tests/integration/voicechat_realtime_conformance_test.py --server ws://127.0.0.1:8080 --audio test_files/asr/wav/test/jfk.wav --check-sampling
```

## Runtime environment variables

| Variable | Default | Description |
|---|---:|---|
| `S2S_BATCH_QUEUE_DELAY_US` | `1000` | Maximum internal stage batching delay |
| `S2S_INGRESS_COHORT_DELAY_US` | `2000` | Initial stream-cohort collection delay |
| `S2S_TTS_SEED` | `0` | Acoustic-token sampling seed; nonzero values enable reproducible sampling |
| `S2S_MAX_STREAMS` | configured value | Override the resident-stream ceiling |
| `S2S_DEBUG_TIMING` | unset | Emit per-stage timing diagnostics |

Environment variables are optional. Start with defaults and change batching
delays only when tuning for a measured workload.
