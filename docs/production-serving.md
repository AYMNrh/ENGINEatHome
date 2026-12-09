# Production serving and integrations

## Current profiles

| Profile | Status | Runtime and placement |
| --- | --- | --- |
| `qwen4-256k` | Qualified default (server production) | Strata 0.1.77 Linux CUDA 12.9 package, release v0.2.29, engine and serving layer from the same tag (since 2026-12-09; 0.1.74 kept for rollback). Stock UD-IQ4_XS, INT8 KV, IQ4_NL Engram locked in RAM, official 2026-12-07 MTP at depth 3, 262,144 tokens |
| `qwen4-1m` | Experimental, validated for long prompts | Strata 0.1.77 since 2026-12-09 (arguments unchanged; `ac85058` kept for rollback), Q4 KV, IQ4_NL Engram in RAM, MTP depth 2, 1,048,576 tokens. Correctness and tool gate passed; 979,629-token capture at 76.4 tok/s decode, needles found; 5–13 % faster than `ac85058` at 4.3K–213K. One long-context capture, so it stays experimental ([ledger](../bench/qwen4/server/gsq2/LEDGER.md#housekeeping-2026-12-09-campaign-closed)) |
| Inkling Balanced, Maximum and OBLITERATED | Available as selectable profiles | See the [catalog](models/README.md) and [profile controls](multi-model-control-center.md) |
| Inkling GSQ 256K (`inkling-gsq`) | Retired 2026-12-09 | Its checkpoint is no longer on the server; the profile was removed and `serving/add_profiles.py` refuses to rebuild it. Benchmarks stay as history |
| Swift 1.5 | Retired | [Historical checkpoint record](removed-models-20261115.md) |

The 0.1.77 upgrade was qualified with the production arguments unchanged: correctness gate passed (code fences after thinking, parallel tool calls, tool-result continuation, streamed = non-streamed, 0 parser failures), decode 125.6 / 137.2 tok/s at 4.3K / 29.4K, 21.3 GB VRAM. It fixes the 0.1.74 serving-layer bug that returned an empty answer when the thinking ended in a closed code fence. Rollback: point the profile's launch config back to the 0.1.74 runtime and restart the gateway.

### Drafting configuration (A/B, 2026-12-09)

`qwen4-256k` keeps MTP depth 3 (`--spec 4`) with the engine's default prompt lookup. A two-pass A/B on the unchanged production arguments (only `--spec` and `--suffix-draft` varied; 175 W) measured the agent replay at 172 tok/s for depth 3 against 160 for depth 2, with or without lookup, while depth 2 without lookup was faster on fresh long prompts (112 / 109 vs 102 / 101 tok/s at 106K / 213K). No alternative met the promotion rule (at least +3 % on the agent replay in both passes without a long-context loss), so nothing changed. Depth 2 without lookup is a candidate for a long-document profile. Results: [leaderboard](leaderboard.md#controlled-server-comparison-gsq-rco-on-the-rtx-2080-ti-2026-12-09), [ledger](../bench/qwen4/server/gsq2/LEDGER.md#closing-work-2026-12-09-after-the-campaign).

Research runs that load a second engine (runtime KLD) use [gsq2_run.sh](../bench/qwen4/server/gsq2/gsq2_run.sh), which unloads the serving engine and verifies that GPU memory and RAM were released before loading another model, with memory and sustained-swap guards and fail-safe cleanup.

## Desktop profiles

The Windows desktop runs Strata natively and is not behind the gateway. `win_serve.sh [PROFILE] [PORT]` stops whatever serves the port and starts the profile, so it also switches models; `win_serve.sh stop` stops it. Profiles are defined in [serve_profile.sh](../bench/qwen4/desktop/maxq/serve_profile.sh).

| Profile | Role | Configuration |
| --- | --- | --- |
| `gsq-fast` (default) | Best measured coding productivity | GSQ-RCO IQ3_XXS, Strata 0.1.77 engine and serving layer, 2026-12-07 MTP depth 2, Q8_0 Engram read directly from the SSD, INT8 KV, 262,144 tokens, prompt lookup off. Identical to the 6/6 coding run |
| `q4kxl-0177` | Higher-fidelity general-purpose alternative | UD-Q4_K_XL with the same engine and settings |
| `max-intelligence` | Highest numerical fidelity | Custom Q6_K + BF16 + Q8_0 Engram on Strata 0.1.74, 512 MiB VRAM reserve (dedicated GPU) |
| `max-context` | 1M-token prompts | Custom Q6 + BF16, Q4 KV, 1,048,576 tokens |

The previous launcher (UD-Q4_K_XL on the PR #7774 `ac85058` engine and serving layer, IQ4_NL Engram in RAM) is kept unchanged as [win_serve-legacy-pr7774.sh](../bench/qwen4/desktop/windows/win_serve-legacy-pr7774.sh); calling `win_serve.sh` with the old arguments (a model directory second) forwards to it. Verified on 2026-12-09: default start in 16 s, OpenCode file-write and shell tool calls, streaming, parallel tool calls, switching to `q4kxl-0177` (29 s) and `max-intelligence` (74 s) and back, with one engine process left running.

Prompt-cache reuse follows one conversation: a request that extends the previous conversation reuses its prefix (13.8K of 13.9K tokens, first token in 0.09-0.15 s on both machines), while a request that diverges earlier, even with an identical system prompt, starts without reuse. Coding agents that extend a single conversation get the full benefit; interleaving unrelated conversations on one server discards it.

The server stays at 175 W. `gpu-power-limit.service` and the installed runtimes are host state. The repository publishes the launcher, profile templates, and measurements. Installing a runtime, selecting a default, and updating the live service remain operator actions.

## Architecture

```mermaid
flowchart LR
    OC[OpenCode or API client] -->|Scoped inference key| GW[ENGINEatHome gateway]
    HA[Home Assistant] -->|Scoped control and analytics key| GW
    GW -->|Loopback OpenAI-compatible API| STRATA[Selected inference process]
    GW --> DB[Local SQLite usage data]
    STRATA --> GPU[GPU and pinned host memory]
```

Bind the gateway to localhost and a trusted private network. Keep the engine listener on `127.0.0.1:18081`. Clients use the gateway on port 8080 in the reference layout. The gateway supports OpenAI-compatible streaming chat and completion, model discovery, and session leases. A request addressing an inactive model returns HTTP 409. Model discovery does not allocate the GPU.

Selection and Apply are distinct. Apply waits for an idle backend without active leases, checks model and runtime artifacts, and verifies a real inference. A failed switch attempts to restore the previous profile and then the configured fallback. Requests and leases protect the current model from unload. The deployed settings allow eight admitted requests, one native sequence, a four-hour request timeout, and idle unload after an hour. Usage logs are local and exclude prompt content.

## Installation and maintenance

1. Set up the qualified engine and weights with the [reproduction guide](qwen4-reproduction.md). Keep a private gateway `config.json` and scoped credentials outside version control. The gateway reads a registry of profiles, model artifact metadata, absolute runtime commands, backend URL, local database path, and key hashes. [Registry tests](../serving/test_serving.py) show the expected schema. Existing deployments should take a private backup before updating the registry.
2. Use a Python environment with `python -m pip install -r serving/requirements.txt`. For an existing registry with the required model artifacts under `~/llm`, `python serving/add_profiles.py --config "$GATEWAY_CONFIG" --qwen4-strata-measured serving/qwen4-measured.json` resolves and verifies both runtime paths, writes per-profile launch configs and updates the registry. Run it against a staging copy first. Check that the registry's `default_profile` is `qwen4-256k` before deploying it. The historical Swift-only bootstrap is documented by its original source, [configure.py](../serving/configure.py).
3. Start the private gateway with `python serving/gateway.py --config "$GATEWAY_CONFIG"`. For systemd, adapt the [sample unit](../serving/engineathome-api.service) to the service account, paths, GPU selector and private listener. The service needs `LimitMEMLOCK=infinity` to match locked-memory runs. Verify `/healthz`, `/v1/models` with an inference key, and one real response. On a shared GPU, drain requests and respect active leases before switching profiles or stopping the service.

Template paths use `${LLM_ROOT}`. The materialized files contain the operator's own absolute paths. Keep those, generated Home Assistant secrets, hostnames, addresses, GPU identifiers and keys outside public commits. The 1M profile uses its own runtime irrespective of the 256K upgrade.

## OpenCode integration

Merge this provider into the client's local OpenCode configuration. Replace the example hostname and set `ENGINEATHOME_API_KEY` from a private inference credential.

```json
{
  "provider": {
    "engineathome": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "ENGINEatHome",
      "options": {
        "baseURL": "http://gateway.example:8080/v1",
        "apiKey": "{env:ENGINEATHOME_API_KEY}",
        "timeout": 14400000
      },
      "models": {
        "qwen4-35b-a3b-256k": {
          "name": "Qwen4 35B Strata 256K",
          "reasoning": true,
          "tool_call": true,
          "limit": {"context": 262144, "output": 32768}
        }
      }
    }
  },
  "model": "engineathome/qwen4-35b-a3b-256k"
}
```

For the desktop's local server, add a second provider with `"baseURL": "http://127.0.0.1:8097/v1"` and a placeholder key (the loopback server has no authentication). The served model id is `qwen4-35b-a3b` for every desktop profile; one model entry per profile name keeps the client labels clear, but the running profile is whichever `win_serve.sh` started.

The output limit is a client allowance. Input plus output must fit the active profile. Separate inference, lifecycle control and read-only analytics credentials by client. The gateway's `/v1/leases` endpoint supports protected long-running sessions.

## Home Assistant integration

The dashboard exposes the active and selected profiles, models, reasoning settings, lifecycle, request and usage telemetry. The generator and installation helper are [ha_files.py](../serving/ha_files.py) and [install_home_assistant.py](../serving/install_home_assistant.py). Use the operator's own HA connectivity and a scoped Home Assistant credential. Preserve generated secrets in the private HA configuration. [Profile switching guide](multi-model-control-center.md) · [Dashboard guide](serving-dashboard.md).
