# desktop-gsq-fast: recommended coding profile (16 GB GPU, Windows)

**Status:** production default on the validated RTX 5070 Ti 16 GB / 64 GB desktop since 2026-12-09.

| Setting | Value |
|---|---|
| Weights | ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS (11.3 GiB of experts) |
| Engine | Strata 0.1.77 (release v0.2.29), native Windows CUDA 13 package |
| Drafter | 2026-12-07 MTP, depth 2 (`--spec 3`), compact iq4_nl pack |
| Prompt lookup | off (`--suffix-draft 0`) |
| Engram | Q8_0, read-only from the SSD (`--ple-io direct`) |
| KV | int8; 20,480 GPU cells per sparse-attention layer; 262,144 tokens |
| Experts | arena mode (all experts pinned in RAM, hot ones cached on the GPU), learned coding profile |
| Reserve | 1,024 MiB VRAM left for the desktop |

## Measured (2026-12-08/09)

| Metric | Value |
|---|---|
| Decode 4.3K / 29K | 288 / 270-271 tok/s (272-301 across earlier sessions with this drafter) |
| Prefill 4.3K / 29K, TTFT | 4,636 / 6,454-6,513 tok/s; 0.9 / 4.5 s |
| Six frozen SWE-bench Verified tasks | 6/6 strict, 28.1 min, 266 tok/s agent-side decode, 98.3 % prompt-cache hits |
| VRAM / engine RAM / peak commit | 14.1 GB / 21.6 GiB / 93.7 of 100.8 GiB |
| GPU expert slots | 8,083 of 10,240 (79 %), 99.3 % hit |
| Quality | KLD 0.118, top-1 87.0 % |
| Start to ready | ~16 s |

## Advantages

- Fastest configuration measured on this GPU.
- The lowest RAM of the Strata desktop profiles: about 5 GiB less than Q4_K_XL.
- Best time per solved coding task.

## Disadvantages

- Lowest numerical fidelity of the recommended profiles.
- A few more tool refusals in short tests: 29-31 of 32 cases; it sometimes declines the `bash` tool.
- The coding evidence is six tasks with one attempt each.

## Adapting

- **Linux, 16 GB:** drop `lib_dirs`. Consider `--ple-io ram` with the IQ4_NL Engram if RAM allows, which needs memlock
  unlimited.
- **Other VRAM sizes:** run `feasibility.py`.
- **Display on the same GPU:** keep the 1,024 MiB reserve.

## Prepare and launch

```bash
python scripts/downloads/download_models.py --profile desktop-gsq-fast --models-dir "$MODELS_DIR" --download
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model gsq-iq3xxs --run
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model mtp-1207 --run
python scripts/launch/serve.py start profiles/desktop-gsq-fast/profile.json
python scripts/launch/smoke_test.py --url http://127.0.0.1:8097
```

Variables: `STRATA_RUNTIME` (from `install_strata.py`), `MODELS_DIR`, optional `LOG_DIR`. See [QUICKSTART.md](../../QUICKSTART.md).
Change a flag without editing the file: `serve.py start ... --override spec=4` (flag name without dashes).
