# desktop-max-context: prompts up to about 1M tokens (custom Q6 + BF16, Q4 KV)

**Status:** validated once on Strata 0.1.74 with the older MTP, at 1,020,043 actual tokens on a dedicated desktop. This
template uses 0.1.77 and the 2026-12-07 MTP (not re-validated at 1M).

| Setting | Value |
|---|---|
| Weights | same as `desktop-max-intelligence` |
| KV | **q4_0**, `--max-context 1048576`, 20,480 GPU cells, the rest pinned in RAM (about 5.6 GiB at 1M) |
| Conversation cache | 1 GiB (`--conversation-cache-mib 1024`) |

## Measured (0.1.74)

| Actual prompt | Prefill | TTFT | Decode | Needles |
|---|---|---|---|---|
| 846,782 | 3,036 tok/s | 279 s | 82.9 | found |
| 1,020,043 | 2,790 tok/s | 366 s | 83.1 | found |

Peak commit 92.2 GiB, minimum available RAM 8.5 GiB, engine private 48.3 GiB. Under the desktop's normal background load
the practical ceiling was about 811K tokens (UD-Q4_K_XL with an mmap Engram).

## Use when

A single document needs more than 256K tokens. For shorter work the 256K profiles are faster (q4_0 KV costs about 20 %
prefill). Close other heavy apps first and run the watchdog.

## Prepare and launch

```bash
python scripts/downloads/download_models.py --profile desktop-max-context --models-dir "$MODELS_DIR" --download
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model mixq6 --run
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model mtp-1207 --run
python scripts/launch/serve.py start profiles/desktop-max-context/profile.json
python scripts/launch/smoke_test.py --url http://127.0.0.1:8097
```

Variables: `STRATA_RUNTIME` (from `install_strata.py`), `MODELS_DIR`, optional `LOG_DIR`. See [QUICKSTART.md](../../QUICKSTART.md).
Change a flag without editing the file: `serve.py start ... --override spec=4` (flag name without dashes).
