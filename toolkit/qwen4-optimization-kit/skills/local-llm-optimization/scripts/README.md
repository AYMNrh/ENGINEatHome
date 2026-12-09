# Skill helper scripts

Standalone copies (Python standard library only) so the skill works even when this folder is used on its own:

| Script | Purpose |
|---|---|
| `detect_hardware.py` | GPU / VRAM / driver / PCIe / RAM / commit / swap / memlock / disk / toolchain inventory (`--json`) |
| `feasibility.py` | Qwen4 memory, commit and disk estimate per validated profile (`--hardware hardware.json`) |
| `watchdog.py` | stop exactly one process tree on low memory, low Windows commit or sustained swap-out |
| `smoke_test.py` | 1-minute correctness gate for any OpenAI-compatible endpoint (stream, tools, continuation, code fences) |

The full toolkit (`../../../scripts/`) adds the engine installer, pinned downloader, converter, profile launcher,
benchmarks (q4bench, correctness gate, drafting A/B, runtime KLD) and the guarded Linux runner. The originals live there;
these copies are kept identical.
