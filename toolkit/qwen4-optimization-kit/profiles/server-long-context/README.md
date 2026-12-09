# server-long-context: experimental 1M profile (22 GB GPU, 32 GB RAM)

**Status:** experimental. Correctness gate passed on 0.1.77, and one long-context capture reached 979,629 tokens. It
was measured with the 2026-12-04 MTP pack; this template uses the 2026-12-07 pack, which was faster in every other test.

| Setting | Value |
|---|---|
| Weights | Unsloth UD-IQ4_XS, all experts on the GPU |
| KV | **q4_0**, 1,048,576 tokens (about 5.6 GiB pinned in RAM) |
| Drafter | MTP depth 2 (`--spec 3`), engine-default prompt lookup |
| Engram | IQ4_NL locked in RAM |
| Conversation cache | 1 GiB |

## Measured (0.1.77)

| Actual prompt | Decode | Notes |
|---|---|---|
| 4.3K / 29K / 106K / 213K | 113.6 / 105.4 / 94.2 / 88.6 | 5-13 % faster than the previous ac85058 engine |
| 477,788 | 87.6 | |
| 979,629 | 76.4 | prefill 934 tok/s, TTFT 17.5 min, needles found |

Engine RSS 26.8 GiB; minimum available RAM 4.1 GB on the 32 GB machine; 70 MiB swapped in 36 min. This is the tightest
fit in the kit: run the watchdog, and keep the machine otherwise idle.

Do not use int8 KV at 1M on 32 GB of RAM: it needs 10.3 GiB and swapped. Do not put the 1M KV in VRAM either: experts get
pushed out.

## Prepare and launch

```bash
python scripts/downloads/download_models.py --profile server-long-context --models-dir "$MODELS_DIR" --download
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model ud-iq4xs --run
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model mtp-1207 --run
python scripts/launch/serve.py start profiles/server-long-context/profile.json
python scripts/launch/smoke_test.py --url http://127.0.0.1:8097
```

Variables: `STRATA_RUNTIME` (from `install_strata.py`), `MODELS_DIR`, optional `LOG_DIR`. See [QUICKSTART.md](../../QUICKSTART.md).
Change a flag without editing the file: `serve.py start ... --override spec=4` (flag name without dashes).
