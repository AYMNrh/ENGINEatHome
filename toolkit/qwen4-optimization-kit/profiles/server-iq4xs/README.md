# server-iq4xs: recommended profile for a 22-24 GB GPU (validated: RTX 2080 Ti 22 GB, Linux)

**Status:** server production since 2026-12-09 (qualified on 0.1.77: correctness gate passed).

| Setting | Value |
|---|---|
| Weights | Unsloth UD-IQ4_XS (16.25 GiB of experts: **all 10,240 slots on the GPU**) |
| Engine | Strata 0.1.77, Linux CUDA 12.9 package |
| Drafter | 2026-12-07 MTP, **depth 3** (`--spec 4`) |
| Prompt lookup | engine default (on) |
| Engram | IQ4_NL, **locked in RAM** (`--ple-io ram`; needs `ulimit -l unlimited`) |
| Experts | `--resident-experts` + uniform profile |
| KV | int8, 20,480 GPU cells per sparse-attention layer, the rest pinned in RAM (2.6 GiB); 262,144 tokens |
| Reserve | 512 MiB |
| Power | 175 W cap on the validated card (optional, see [linux-turing.md](../../guides/linux-turing.md)) |

## Measured (two passes, medians)

| Metric | Value |
|---|---|
| Decode 4.3K / 29K / 106K / 213K | 137.2 / 128.4 / 101.8 / 101.2 tok/s |
| Draft acceptance | 0.59 / 0.61 / 0.44 / 0.45 |
| Agent replay (6 turns) | 171.8 / 172.2 tok/s, 12/12 valid tool calls |
| Prefill, TTFT | ~1,490-1,630 tok/s; 2.8 s at 4.3K, 142 s at 213K |
| Memory | VRAM 21.3 GB; engine RSS ≤ 23.1 GiB; min available RAM ≥ 6.8 GB; no swap |
| Quality | KLD 0.055, top-1 91.0 %; 36/36 code-fence answers, 6/6 parallel tool calls, 0 parser failures |

## Alternative: `profile-longdoc-depth2.json` (not the default)

MTP depth 2 with prompt lookup off.

| | This alternative | Production |
|---|---|---|
| Decode 4.3K / 29K / 106K / 213K | 147.9 / 133.2 / 112.3 / 108.7 | 137.2 / 128.4 / 101.8 / 101.2 |
| Agent replay | 160.5 | 172 |

It is 8-10 % faster on fresh 106K-213K prompts and 7 % slower on short agent turns. Use it for document analysis rather
than coding agents:

```bash
python scripts/launch/serve.py start profiles/server-iq4xs/profile-longdoc-depth2.json
```

## Why not GSQ here

IQ4_XS is already fully resident, so GSQ's smaller experts gain nothing. GSQ's IQ1-IQ3 kernels were 4-12 % slower on
Turing, and it has about 2x the KLD. See [HARDWARE-RECOMMENDATIONS.md](../../HARDWARE-RECOMMENDATIONS.md#why-iq4_xs-and-not-gsq-on-this-card).

## Prepare and launch

```bash
python scripts/downloads/download_models.py --profile server-iq4xs --models-dir "$MODELS_DIR" --download
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model ud-iq4xs --run
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model mtp-1207 --run
python scripts/launch/serve.py start profiles/server-iq4xs/profile.json
python scripts/launch/smoke_test.py --url http://127.0.0.1:8097
```

Variables: `STRATA_RUNTIME` (from `install_strata.py`), `MODELS_DIR`, optional `LOG_DIR`. See [QUICKSTART.md](../../QUICKSTART.md).
Change a flag without editing the file: `serve.py start ... --override spec=4` (flag name without dashes).
