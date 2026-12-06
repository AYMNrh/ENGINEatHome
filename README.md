# ENGINEatHome

ENGINEatHome is a local-inference research and serving project. It measures how model precision, GPU placement, host memory, and context length affect practical workloads, then serves qualified profiles through a private OpenAI-compatible gateway.

[Model catalog](docs/models/README.md) · [Benchmark leaderboard](docs/leaderboard.md) · [Mixed-precision method](docs/mixed-precision.md) · [Reproduction](docs/qwen4-reproduction.md) · [Serving and integrations](docs/production-serving.md) · [Benchmark data](docs/results/qwen4-campaign.json)

## What runs today

| Host | Hardware | Qualified or recommended configuration |
| --- | --- | --- |
| Ubuntu server | RTX 2080 Ti 22 GB, Ryzen 5 2600, 32 GB DDR4, 175 W cap | `qwen4-256k` is the gateway default. Strata 0.1.74, UD-IQ4_XS, IQ4_NL Engram locked in RAM, INT8 KV, MTP depth 2 |
| Windows desktop | RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5 | Native Strata 0.1.74 with UD-Q4_K_XL is the fast daily driver. Custom Q6_K experts + BF16 dense + Q8_0 Engram is the maximum-fidelity alternative |

The server's experimental `qwen4-1m` retains its earlier validated runtime and Q4 KV settings. Inkling profiles remain available. Swift 1.5 was removed and appears as a historical baseline. The selective and full server BF16 mixes are experimental candidates. See the [model cards](docs/models/README.md) for individual status, checkpoint hashes and launch recipes.

## Validated highlights

| Result | Measured outcome |
| --- | --- |
| Server production | 121.9 tok/s at 29.4K and 105.0 tok/s at 105.8K on Strata 0.1.74 |
| Selective BF16 experiment | 101.7 tok/s at 105.8K, 99.8% decode expert-cache hit rate, zero swap during timed requests |
| Desktop daily driver | 202.2 tok/s at 29.4K on the dedicated Windows capture |
| Desktop highest practical fidelity | Custom Q6 + BF16 with Q8_0 Engram, KLD 0.023606 and 94.332% top-1 agreement against the quantized reference |
| Longest verified prompts | Server 983,021 at 79.4 tok/s. Desktop custom Q6 1,020,043 at 83.1 tok/s. Desktop stock Q4 811,392 at 96.7 tok/s |
| Frozen coding subset | 6/6 strict for server IQ4_XS on the historical engine and desktop custom Q6 + BF16. Each used the same six selected SWE-bench Verified tasks |

![Server decode at 29.4K and 105.8K under a 175 W cap](docs/assets/qwen4-decode.svg)

The [leaderboard](docs/leaderboard.md) separates hardware, engine versions, draft depth and workloads. Its context figures are populated input lengths. KLD measures the difference from a quantized probability distribution. The six-task coding subset and tool-replay results have separate success criteria. Earlier campaigns are indexed in the [benchmark archive](docs/benchmark-results.md).

## Gateway and clients

The gateway owns a loopback inference process, publishes authenticated `/v1` endpoints, and manages profile changes, request leases, idle unloading, and local usage metrics. Home Assistant provides profile selection and observability. OpenCode connects through an OpenAI-compatible provider and a scoped inference key. The [serving guide](docs/production-serving.md) covers the trust boundary, deployment layout and client configuration. The [architecture audit](docs/architecture-audit.md) and [illustrated guide](docs/guide/guide.html) describe earlier system designs and their context.

## Install or reproduce

1. Install Python and the engine build for your GPU from its upstream release. Use the pinned checkpoint links and SHA256 values in the [model catalog](docs/models/README.md).
2. Follow the [Strata preparation and launch instructions](docs/qwen4-reproduction.md). For mixed weights, follow the [conversion recipe](docs/mixed-precision.md).
3. Run a small local probe first. The benchmark capture commands are in the [reproduction guide](docs/qwen4-reproduction.md). Set up the [gateway](docs/production-serving.md) separately if you want shared access.

Regenerate the public tables, model cards, JSON and SVG without running inference:

```sh
python -m bench.qwen4.publication
python -m bench.qwen4.publication --check
```

## Limits and open questions

Cold prefill at around one million tokens took **6–17 minutes** in the verified runs. The Windows commit limit and the server's 32 GB RAM constrain locked-weight and Engram configurations. Basalt's fixed-prompt speed and tool replay gave different rankings. Follow-up work would need repeated runs with comparable engine settings, a broader coding sample, and matched placement before promoting any experimental profile.
