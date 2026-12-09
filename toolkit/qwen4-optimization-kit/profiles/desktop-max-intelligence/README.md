# desktop-max-intelligence: maximum numerical fidelity (custom Q6_K experts + BF16 dense)

**Status:** validated alternative on Strata **0.1.74** with the older MTP weights. This template uses 0.1.77 and the
2026-12-07 MTP, a combination measured only without speculation (102-109 tok/s). Re-check with `smoke_test.py` and a
short q4bench before relying on it.

| Setting | Value |
|---|---|
| Weights | "MIX-Q6E-BF16D": Unsloth UD-Q6_K_XL with 300 dense projections taken as BF16 from UD-Q8_K_XL ([recipe](../../guides/mixed-precision.md)) |
| Engram | Q8_0 direct |
| Reserve | **512 MiB**: a dedicated GPU only (1,024 MiB costs 5-6 % decode but is safe with a display) |
| Prompt lookup | engine default |

## Measured (0.1.74)

| Metric | Value |
|---|---|
| Quality | **KLD 0.0236, top-1 94.33 %**: the best measured, better than Q8_0 everywhere (0.0285) |
| Decode 4.3K / 29K / 106K | 148.8 / 151.5 / 143.4 tok/s (512 MiB reserve) |
| Six frozen SWE-bench Verified tasks | 6/6 strict, 54.0 min (older engine; not directly comparable) |
| VRAM / engine private / peak commit | 15.3 GB / 47 GiB / 89-91 GiB |
| GPU expert slots | 2,509 (25 %) |

## Advantages

- The closest output to the reference.
- Clean tool behaviour.

## Disadvantages

- The slowest profile.
- About 123 GB of disk during preparation (it streams donor tensors instead of downloading 40 GB).
- Needs a dedicated machine: it peaked at 98 GiB commit when the desktop was busy.

## Prepare and launch

```bash
python scripts/downloads/download_models.py --profile desktop-max-intelligence --models-dir "$MODELS_DIR" --download
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model mixq6 --run
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model mtp-1207 --run
python scripts/launch/serve.py start profiles/desktop-max-intelligence/profile.json
python scripts/launch/smoke_test.py --url http://127.0.0.1:8097
```

Variables: `STRATA_RUNTIME` (from `install_strata.py`), `MODELS_DIR`, optional `LOG_DIR`. See [QUICKSTART.md](../../QUICKSTART.md).
Change a flag without editing the file: `serve.py start ... --override spec=4` (flag name without dashes).
