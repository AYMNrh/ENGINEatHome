# Monitoring and validation (multi-GPU)

Kit scripts (one copy for both skills):

| Kit script | Use |
|---|---|
| `scripts/monitoring/watchdog.py` | stops **only** the given engine process trees when available RAM, Windows commit headroom or Linux swap cross a threshold. Several targets: `--pidfile logs/serve-8097.pid --pidfile logs/serve-8098.pid --stop newest` (or `all`). Arm it for every stage-4 and stage-5 run. |
| `scripts/monitoring/status_page.py` | on-demand local dashboard (127.0.0.1:8770, exits after 30 idle minutes): per-GPU utilisation, memory, temperature, power, PCIe link; host RAM, commit/swap, CPU, disk MB/s; each backend's health, queue, tok/s, prefill, cache reuse, draft acceptance; gateway status. `--once` prints one JSON snapshot. |
| `scripts/validation/dual_gpu_verify.py` | proves which GPU does the work: per-endpoint solo, then together; `--expect-split` requires both GPUs busy for one request; prints the engine's placement lines. |
| `scripts/validation/api_conformance.py` | 13-14 OpenAI-API checks (stream, tools, JSON mode, max_tokens, auth, cancellation, isolation, context overflow) for a server or the gateway. |
| `scripts/monitoring/memwatch_windows.ps1` | Windows CSV telemetry + guard (single engine by process name). |

This skill adds `../benchmarking/concurrent_bench.py` (solo vs together) and `../hardware-audit/gpu_topology_audit.py`.
