# Production serving and integrations

## Current profiles

| Profile | Status | Runtime and placement |
| --- | --- | --- |
| `qwen4-256k` | Qualified default | Strata 0.1.74 Linux CUDA 12.9 package, release v0.2.26, engine revision `119f81f2e`. UD-IQ4_XS, INT8 KV, IQ4_NL Engram in RAM and MTP depth 2 |
| `qwen4-1m` | Experimental, validated for long prompts | Strata `ac85058`, Q4 KV, IQ4_NL Engram in RAM. The configured MTP depth is 2. The 983,021-token benchmark used depth 1 |
| Inkling Balanced, Maximum and OBLITERATED | Available as selectable profiles | See the [catalog](models/README.md) and [profile controls](multi-model-control-center.md) |
| Swift 1.5 | Retired | [Historical checkpoint record](removed-models-20261115.md) |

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

The output limit is a client allowance. Input plus output must fit the active profile. Separate inference, lifecycle control and read-only analytics credentials by client. The gateway's `/v1/leases` endpoint supports protected long-running sessions.

## Home Assistant integration

The dashboard exposes the active and selected profiles, models, reasoning settings, lifecycle, request and usage telemetry. The generator and installation helper are [ha_files.py](../serving/ha_files.py) and [install_home_assistant.py](../serving/install_home_assistant.py). Use the operator's own HA connectivity and a scoped Home Assistant credential. Preserve generated secrets in the private HA configuration. [Profile switching guide](multi-model-control-center.md) · [Dashboard guide](serving-dashboard.md).
