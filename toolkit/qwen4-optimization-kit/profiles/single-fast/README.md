# single-fast: one GSQ model split over both GPUs (Mode B)

**Status: PROPOSED.** Never run on the target machine. Mode file: `dual-gpu-balanced.json`, port 8099,
model id `qwen4-gsq-distributed`.

| Setting | Value | Why |
|---|---|---|
| Placement | `"gpu": [0, 1]`, `"layer_split": "auto"` (serve.py writes the array form: Strata issue #8011) | pipeline split; each card holds its layers' dense weights, experts and KV |
| Experts | `--resident-experts` | every expert should be on a GPU; the host keeps almost nothing |
| Context | 262,144, int8 KV, 20,480 window per layer on the GPU | same as the validated desktop profile |
| Conversation cache | 1,024 MiB | one process only |
| Drafter | MTP depth 2, lookup off | as validated |

**Memory plan:** ~19 layers on GPU 0 (display), ~21 + head + MTP on GPU 1; 100 % experts on the GPUs; host ~5-7 GiB.

**Expected (hypothesis):** per-token decode close to one card that holds everything (a split adds a hand-off per
token), no expert misses, better long-prompt behaviour than one 16 GB card with 79 % experts resident. Compare against
`single-gpu-fast` in stage 3; keep the split only if it wins for the real workload.

**Use for:** one agent, maximum headroom. **Avoid for:** two agents at once (use `dual-fast`).
