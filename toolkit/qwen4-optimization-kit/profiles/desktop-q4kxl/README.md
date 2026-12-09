# desktop-q4kxl: higher-fidelity alternative (16 GB GPU, Windows)

**Status:** validated alternative. It is the control of the controlled comparison: identical to `desktop-gsq-fast` except
for the weights.

| Setting | Value |
|---|---|
| Weights | Unsloth UD-Q4_K_XL (19.9 GiB of experts) |
| Everything else | same as `desktop-gsq-fast` |

## Measured

| Metric | Value |
|---|---|
| Decode 4.3K / 29K | 207 / 203-204 tok/s |
| Six frozen SWE-bench Verified tasks | 6/6 strict, 42.6 min, 216 tok/s agent-side decode |
| Quality | KLD 0.041, top-1 92.5 %; 0 invalid tool calls in the coding run; 31-32/32 tool suite |
| VRAM / engine RAM / peak commit | 14.1 GB / 26.5 GiB / 92.7 GiB (an idle 5 GB app had to be stopped) |
| GPU expert slots | 4,335 (42 %) |

## Advantages

- About 3x lower KLD than GSQ.
- Cleaner tool-call record.
- The broadest community testing of these weights (Unsloth dynamic quant).

## Disadvantages

- About 25 % slower decode than GSQ on this GPU.
- About 5 GiB more RAM and commit.
- Took 42.6 min against GSQ's 28.1 min on the coding subset.

## Prepare and launch

```bash
python scripts/downloads/download_models.py --profile desktop-q4kxl --models-dir "$MODELS_DIR" --download
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model ud-q4kxl --run
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model mtp-1207 --run
python scripts/launch/serve.py start profiles/desktop-q4kxl/profile.json
python scripts/launch/smoke_test.py --url http://127.0.0.1:8097
```

Variables: `STRATA_RUNTIME` (from `install_strata.py`), `MODELS_DIR`, optional `LOG_DIR`. See [QUICKSTART.md](../../QUICKSTART.md).
Change a flag without editing the file: `serve.py start ... --override spec=4` (flag name without dashes).
