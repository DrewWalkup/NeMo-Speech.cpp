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

### Enhanced linguistic decoder (experimental, not yet validated)

Only request this path when `session.created.session.capabilities.enhanced_text_sampling` is true. The ordinary `text_sampling` flag alone only guarantees the original four fields. No override selects the enhanced decoder implicitly.

```json
{"type":"session.update","session":{"sampling":{"mode":"enhanced","temperature":0.5,"top_p":0.95,"repetition_penalty":1.05,"repeat_last_n":128,"top_k":0,"min_p":0.05,"dry_multiplier":0.8,"loop_guard":true}}}
```

| Enhanced-only field | Range | Default |
|---|---|---|
| `repeat_last_n` | integer 0–4096; 0 disables token penalties | 128 accepted words/subwords |
| `top_k` | integer 0–4096; 0 disables | 0 |
| `min_p` | 0–1; 0 disables | 0 |
| `dry_multiplier` | 0–10; 0 disables sequence penalties | 0 |
| `loop_guard` | boolean; requires `repetition_loop_guard` capability | false |

`mode` persists across partial updates. `mode: "reference"` removes enhanced-only settings, retains the four shared values and restores the original response shape. The enhanced response includes `mode` and all enhanced fields. Send overrides before audio. The example is an experiment, not a measured optimum.

Greedy PAD/BOS/EOS wins are preserved. Otherwise the enhanced chain selects only linguistic candidates. Rolling penalties use finalized tokens across replies; PAD consumes no history. Native BOS/EOS reset only DRY (base 1.75, allowed length 2, window 256). After penalties, zero temperature chooses greedily; positive temperature applies scaling, top-k, top-p and min-p before the per-stream seeded draw. Temperature 1 has no reference shortcut in this mode. Corrections occur before acceptance. This does not change function logits, RNN-T, the acoustic sampler or model weights.

`loop_guard` is a last resort after sampling. It looks for an exact repeated suffix of 1–32 linguistic tokens, at least three consecutive copies and at least 18 tokens in total. It ignores PAD, resets at BOS/EOS, and retains at most 96 tokens per stream. On the following frame it lets native corrections run first, then ends an active looping reply with EOS and forced TTS silence if needed. The final `response.output_audio_transcript.done` carries `finish_reason: "repetition_loop"`. A client can exclude this transcript from future context. This does not mute previously emitted audio or reset the LLM cache. Disable it when literal repetition is wanted.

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
