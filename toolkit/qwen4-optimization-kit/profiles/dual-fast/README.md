# dual-fast: one GSQ instance per GPU (Mode A)

**Status: PROPOSED.** Derived from the validated `desktop-gsq-fast` profile; never run on two GPUs or on a 32 GB machine.
Mode file: `skills/multi-gpu-optimization/profiles/example-configurations/dual-gpu-independent-gsq.json`.

| Setting | Value | Why |
|---|---|---|
| Weights | GSQ-RCO IQ3_XXS (one copy on disk, read by both instances) | the only Qwen4 quant where a full instance fits each 16 GB card with most experts on the GPU |
| Instances | GPU 0 → 127.0.0.1:8097 `qwen4-gsq-gpu0` (reserve 1024 MiB); GPU 1 → :8098 `qwen4-gsq-gpu1` (reserve 512) | put the larger reserve on the display card |
| Experts | `--resident-experts` | host keeps only the experts each card lacks; two full arenas (≥ 11.3 GiB each) do not fit 32 GB |
| Engram | Q8_0 `--ple-io direct` | no locked RAM copy per process |
| Context | 65,536 to start (`max-context` override for more) | host RAM, not VRAM, limits Mode A; 256K estimated possible, not tested |
| KV | int8, 20,480-token window on the GPU | the rest of the window lives in pinned RAM per process |
| Conversation cache | 512 MiB per instance | the automatic size can take up to 8 GiB per engine |
| Drafter | 2026-12-07 MTP depth 2 (`--spec 3`), prompt lookup off | as validated on the desktop |

**Memory plan (dual_gpu_plan.py, Windows, display on GPU 0, 24 GiB available):** GPU 0 ~79 % experts on the GPU,
GPU 1 ~100 %; host ~12.7 GiB at 32-64K, ~14.7 GiB at 128K, ~17.3 GiB at 256K; 512K and above do not fit.

**Expected (hypothesis, not measured):** each instance near the single-card baseline (288 / 271 tok/s at 4.3K / 29K on
the desktop); some loss when both decode at once (shared CPU, RAM, PCIe, SSD). Measure with
`concurrent_bench.py`.

**Use for:** two agents or two people at once. **Avoid for:** contexts beyond 128K on 32 GB.

Start: `python scripts/launch/multi_serve.py up skills/multi-gpu-optimization/profiles/example-configurations/dual-gpu-independent-gsq.json`
