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

## Model fidelity cards

Cards are ordered by mean KLD against the UD-Q8_K_XL + Q8_0 Engram reference. Expand a card for prefill and decode bar charts at measured prompt lengths, with time to first token, peak VRAM and host RAM, disk reads, and GPU power. Select the image for raw results and reproduction commands. [Fidelity leaderboard](docs/leaderboard.md#distribution-fidelity)

<!-- QWEN4 FIDELITY CARDS START -->

**#1 · Desktop custom Q6_K + BF16 + Q8_0 Engram · KLD 0.02361 · Top-1 94.33% (#1) · PPL 5.9382 · 29K decode 151.5 tok/s**

[![#1 · Desktop custom Q6_K + BF16 + Q8_0 Engram · KLD 0.02361 · Top-1 94.33% (#1) · PPL 5.9382 · 29K decode 151.5 tok/s](docs/assets/qwen4-benchmark-desktop-mixq6.png)](docs/models/desktop-mixq6.md)

<details>
<summary>#2 · Qwen4 Q8_0 quality control · KLD 0.02853 · Top-1 93.44% (#2) · PPL 5.9236 · No matched serving run</summary>

[![#2 · Qwen4 Q8_0 quality control · KLD 0.02853 · Top-1 93.44% (#2) · PPL 5.9236 · No matched serving run](docs/assets/qwen4-benchmark-q80.png)](docs/models/q80.md)

</details>

<details>
<summary>#3 · Desktop custom Q6 + BF16 + IQ4_NL Engram · KLD 0.02965 · Top-1 93.34% (#4) · PPL 5.9579 · 29K decode 100.3 tok/s</summary>

[![#3 · Desktop custom Q6 + BF16 + IQ4_NL Engram · KLD 0.02965 · Top-1 93.34% (#4) · PPL 5.9579 · 29K decode 100.3 tok/s](docs/assets/qwen4-benchmark-desktop-mixq6-iq4.png)](docs/models/desktop-mixq6-iq4.md)

</details>

<details>
<summary>#4 · Desktop Qwen4 UD-Q6_K_XL · KLD 0.03080 · Top-1 93.43% (#3) · PPL 5.9358 · 29K decode 153.1 tok/s</summary>

[![#4 · Desktop Qwen4 UD-Q6_K_XL · KLD 0.03080 · Top-1 93.43% (#3) · PPL 5.9358 · 29K decode 153.1 tok/s](docs/assets/qwen4-benchmark-desktop-q6kxl.png)](docs/models/desktop-q6kxl.md)

</details>

<details>
<summary>#5 · Desktop Q4_K_XL + BF16 dense · KLD 0.04082 · Top-1 92.18% (#7) · PPL 5.9703 · 29K decode 150.4 / 160.5 tok/s (RAM / SSD)</summary>

[![#5 · Desktop Q4_K_XL + BF16 dense · KLD 0.04082 · Top-1 92.18% (#7) · PPL 5.9703 · 29K decode 150.4 / 160.5 tok/s (RAM / SSD)](docs/assets/qwen4-benchmark-desktop-q4-bf16.png)](docs/models/desktop-q4-bf16.md)

</details>

<details>
<summary>#6 · Desktop Q4_K_XL + Q8_0 Engram · KLD 0.04099 · Top-1 92.47% (#5) · PPL 5.9337 · 29K decode 189.7 tok/s</summary>

[![#6 · Desktop Q4_K_XL + Q8_0 Engram · KLD 0.04099 · Top-1 92.47% (#5) · PPL 5.9337 · 29K decode 189.7 tok/s](docs/assets/qwen4-benchmark-desktop-q4-q8.png)](docs/models/desktop-q4-q8.md)

</details>

<details>
<summary>#7 · Desktop Qwen4 UD-Q4_K_XL · KLD 0.04224 · Top-1 92.25% (#6) · PPL 5.9299 · 29K decode 202.2 tok/s</summary>

[![#7 · Desktop Qwen4 UD-Q4_K_XL · KLD 0.04224 · Top-1 92.25% (#6) · PPL 5.9299 · 29K decode 202.2 tok/s](docs/assets/qwen4-benchmark-desktop-q4kxl.png)](docs/models/desktop-q4kxl.md)

</details>

<details>
<summary>#8 · Server IQ4_XS + full BF16 dense · KLD 0.04891 · Top-1 91.78% (#8) · PPL 5.9792 · 29K decode 103.5 tok/s</summary>

[![#8 · Server IQ4_XS + full BF16 dense · KLD 0.04891 · Top-1 91.78% (#8) · PPL 5.9792 · 29K decode 103.5 tok/s](docs/assets/qwen4-benchmark-server-full-bf16.png)](docs/models/server-full-bf16.md)

</details>

<details>
<summary>#9 · Server IQ4_XS + selective BF16 · KLD 0.05297 · Top-1 91.45% (#9) · PPL 5.9843 · 29K decode 107.9 tok/s</summary>

[![#9 · Server IQ4_XS + selective BF16 · KLD 0.05297 · Top-1 91.45% (#9) · PPL 5.9843 · 29K decode 107.9 tok/s](docs/assets/qwen4-benchmark-server-selective-bf16.png)](docs/models/server-selective-bf16.md)

</details>

<details>
<summary>#10 · Server Qwen4 256K INT8 KV · KLD 0.05505 · Top-1 91.01% (#10) · PPL 5.9641 · 29K decode 121.9 tok/s</summary>

[![#10 · Server Qwen4 256K INT8 KV · KLD 0.05505 · Top-1 91.01% (#10) · PPL 5.9641 · 29K decode 121.9 tok/s](docs/assets/qwen4-benchmark-server-256k.png)](docs/models/server-256k.md)

</details>

<details>
<summary>#11 · Desktop Basalt NVFP4 + MTP · KLD 0.06616 · Top-1 90.06% (#11) · PPL 6.0103 · 29K decode 274.1 tok/s</summary>

[![#11 · Desktop Basalt NVFP4 + MTP · KLD 0.06616 · Top-1 90.06% (#11) · PPL 6.0103 · 29K decode 274.1 tok/s](docs/assets/qwen4-benchmark-basalt-mtp.png)](docs/models/basalt-mtp.md)

</details>

<!-- QWEN4 FIDELITY CARDS END -->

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

With Pillow installed, run `python -m bench.qwen4_fidelity_cards` to regenerate the PNG cards and their README entries from the published JSON.

## Limits and open questions

Cold prefill at around one million tokens took **6–17 minutes** in the verified runs. The Windows commit limit and the server's 32 GB RAM constrain locked-weight and Engram configurations. Basalt's fixed-prompt speed and tool replay gave different rankings. Follow-up work would need repeated runs with comparable engine settings, a broader coding sample, and matched placement before promoting any experimental profile.
