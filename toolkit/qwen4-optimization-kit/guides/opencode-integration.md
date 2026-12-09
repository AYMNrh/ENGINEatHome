# OpenCode with local Qwen4 (one or two GPUs)

How to point OpenCode at the local servers or the gateway, with one model entry per backend, correct context limits
and compaction.

**Evidence.** OpenCode's configuration format was checked against its documentation on 2026-12-09
(<https://opencode.ai/docs/providers/>, <https://opencode.ai/docs/models/>, <https://opencode.ai/docs/config/>,
schema <https://opencode.ai/config.json>). The **legacy** form below is the configuration shape we ran with OpenCode
1.18.16 against local OpenAI-compatible servers during the campaign. The **current** form follows the 2026-12 docs and has **not** been run by us yet;
the docs say the legacy keys are deprecated but still accepted. Dual-GPU endpoints are PROPOSED (see
[dual-5070ti-quickstart.md](dual-5070ti-quickstart.md)).

## The four model entries

| OpenCode model | Server id | Endpoint (direct) | Mode | Server context (`--max-context`) |
|---|---|---|---|---|
| `qwen4/gsq-gpu0` | `qwen4-gsq-gpu0` | 127.0.0.1:8097 | dual-fast | 65,536 (raise after testing) |
| `qwen4/gsq-gpu1` | `qwen4-gsq-gpu1` | 127.0.0.1:8098 | dual-fast | 65,536 |
| `qwen4/gsq-distributed` | `qwen4-gsq-distributed` | 127.0.0.1:8099 | single-fast | 262,144 |
| `qwen4/gsq-long` | `qwen4-gsq-long` | 127.0.0.1:8099 | single-long | 262,144 / 524,288 / 1,048,576 by stage |
| `qwen4/gsq` (gateway only) | pool alias `qwen4-gsq` | gateway 8080 | dual-fast | 65,536 |

Through the gateway (`http://127.0.0.1:8080/v1`) all entries share one base URL and one client key; the `modelID` picks
the backend. Only the models of the **active** mode answer; the others return an error until you switch modes.

## Four numbers that must agree

| Number | Where | Rule |
|---|---|---|
| **Context capacity** | server `--max-context` | what the engine allocated KV for; prompts above it are refused (HTTP 400), never silently truncated (our conformance check verifies this) |
| **Client context limit** | OpenCode `limit.context` | ≤ server capacity. Set it equal, or a few K lower to leave room for template tokens |
| **Output reserve** | OpenCode `limit.output` (and the request's `max_tokens`) | room for the answer **inside** the context: prompt + output ≤ capacity. 8K-16K for code edits; 32K if long reasoning is on |
| **Usable input / compaction** | `limit.input` (optional) and top-level `compaction` | OpenCode compacts automatically from `limit.input` capped at `limit.context`, keeping `buffer` of the window free. Set `limit.input = context - output` so compaction triggers before the server would refuse |

Example, dual-fast at 65,536: `context 65536`, `output 8192`, `input 57344`, `compaction.buffer "15%"` → OpenCode
starts compacting around 48-49K tokens of history, well before the server's limit. With 262,144: `output 16384`,
`input 245760`.

Long sessions are slower: decode falls with depth (our desktop single card: 288 tok/s at 4.3K, 271 at 29K; the server
IQ4_XS: 137 → 101 tok/s from 4.3K to 213K), and every compaction costs one prefill. A lower compaction threshold keeps
agents fast; raise it only when the task needs the long history.

## Current schema (OpenCode docs, 2026-12; not yet run by us)

`~/.config/opencode/opencode.json` (or `<project>/opencode.json`):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "qwen4/gsq-gpu0",
  "compaction": { "auto": true, "keep": { "tokens": 15000 }, "buffer": "15%" },
  "providers": {
    "qwen4": {
      "name": "Local Qwen4",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "{env:QWEN4_API_KEY}",
        "timeout": false
      },
      "models": {
        "gsq-gpu0": {
          "modelID": "qwen4-gsq-gpu0", "name": "Qwen4 GSQ (GPU 0)",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 65536, "input": 57344, "output": 8192 },
          "body": { "reasoning_effort": "off" }
        },
        "gsq-gpu1": {
          "modelID": "qwen4-gsq-gpu1", "name": "Qwen4 GSQ (GPU 1)",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 65536, "input": 57344, "output": 8192 },
          "body": { "reasoning_effort": "off" }
        },
        "gsq": {
          "modelID": "qwen4-gsq", "name": "Qwen4 GSQ (either GPU, sticky per session)",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 65536, "input": 57344, "output": 8192 },
          "body": { "reasoning_effort": "off" }
        },
        "gsq-distributed": {
          "modelID": "qwen4-gsq-distributed", "name": "Qwen4 GSQ (both GPUs)",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 262144, "input": 245760, "output": 16384 },
          "body": { "reasoning_effort": "off" }
        },
        "gsq-long": {
          "modelID": "qwen4-gsq-long", "name": "Qwen4 GSQ long context",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 262144, "input": 245760, "output": 16384 },
          "body": { "reasoning_effort": "off" }
        }
      }
    }
  }
}
```

Notes from the docs (2026-12-09): the `models` key (`gsq-gpu0`) is what you select (`qwen4/gsq-gpu0`); `modelID` is
what is sent to the server. `{env:VAR}` reads an environment variable (an unset one becomes an empty string).
Per-model `body` is merged into the request; the docs do not state that `openai-compatible` forwards
`reasoning_effort` unchanged, so **check it**: run a request and look for `reasoning_content` in the server's answer
or in `/metrics`. Reasoning variants (off / low / high) can be declared with `variants`. When `gsq-long` runs a later
stage, raise its `limit` to match (524,288 / 1,048,576).

Direct connection without the gateway: one provider per port (e.g. `qwen4-gpu0` with `baseURL`
`http://127.0.0.1:8097/v1` and the backend key), same model entries.

## Legacy schema (the shape we ran with OpenCode 1.18.16)

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "qwen4/qwen4-gsq-gpu0",
  "compaction": { "auto": true, "prune": true, "reserved": 8192 },
  "provider": {
    "qwen4": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Local Qwen4",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "{env:QWEN4_API_KEY}", "timeout": 600000 },
      "models": {
        "qwen4-gsq-gpu0": {
          "name": "Qwen4 GSQ (GPU 0)", "tool_call": true, "reasoning": false,
          "limit": { "context": 65536, "output": 8192 },
          "options": { "reasoning_effort": "off", "chat_template_kwargs": { "enable_thinking": false } }
        },
        "qwen4-gsq-gpu1":        { "name": "Qwen4 GSQ (GPU 1)",  "tool_call": true, "reasoning": false, "limit": { "context": 65536,  "output": 8192 },
                                   "options": { "reasoning_effort": "off", "chat_template_kwargs": { "enable_thinking": false } } },
        "qwen4-gsq":             { "name": "Qwen4 GSQ (sticky)", "tool_call": true, "reasoning": false, "limit": { "context": 65536,  "output": 8192 },
                                   "options": { "reasoning_effort": "off", "chat_template_kwargs": { "enable_thinking": false } } },
        "qwen4-gsq-distributed": { "name": "Qwen4 GSQ (2 GPUs)", "tool_call": true, "reasoning": false, "limit": { "context": 262144, "output": 16384 },
                                   "options": { "reasoning_effort": "off", "chat_template_kwargs": { "enable_thinking": false } } },
        "qwen4-gsq-long":        { "name": "Qwen4 GSQ long",     "tool_call": true, "reasoning": false, "limit": { "context": 262144, "output": 16384 },
                                   "options": { "reasoning_effort": "off", "chat_template_kwargs": { "enable_thinking": false } } }
      }
    }
  }
}
```

In the legacy form the model key is also the id sent to the server, so keys equal the server ids; per-model `options`
are added to the request body (that is how the extra sampling and template fields reached the server in our runs).
`compaction.reserved` (deprecated in the current docs) kept 8,192 tokens free. For thinking, use
`"reasoning": true` and `"reasoning_effort": "low"` (or `"medium"`/`"high"`) with `"enable_thinking": true`, and a
larger `output` limit.

## Running agents

```bash
export QWEN4_API_KEY=...            # PowerShell: $env:QWEN4_API_KEY = "..."
opencode                            # interactive; /models to pick qwen4/gsq-gpu1 for this session
opencode run --model qwen4/gsq-gpu0 "Fix the failing test in tests/test_parser.py"
```

Two agents at once (dual-fast): two terminals, two git worktrees, two explicit models:

```bash
cd ../proj-agent1 && opencode run --model qwen4/gsq-gpu0 "task A"
cd ../proj-agent2 && opencode run --model qwen4/gsq-gpu1 "task B"
```

Explicit per-agent models give perfect cache affinity. The `qwen4/gsq` alias also sticks to one GPU per session (the
gateway hashes the first system + user message when no `X-Session-Id` header is sent), and puts a new session on the
less busy GPU; it is convenient, but two agents may land on the same GPU if one is idle when the other starts.

## Checks before real work

1. `python KIT/scripts/validation/api_conformance.py --url http://127.0.0.1:8080 --model qwen4-gsq-gpu0 --api-key-file client-keys.txt`
   (tool calls, tool results, streaming, cancellation, context overflow).
2. One short OpenCode task per model entry, watching `/metrics` or `status_page.py`: the request must reach the
   intended backend and GPU, and the second turn must show prompt-cache reuse (`reused` tokens).
3. A long session that crosses the compaction threshold: OpenCode compacts, the server never returns 400.
