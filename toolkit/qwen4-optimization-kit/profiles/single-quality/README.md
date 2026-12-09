# single-quality: UD-Q4_K_XL split over both GPUs (Mode B')

**Status: PROPOSED.** THIRD-PARTY evidence only. Mode file: `dual-gpu-max-intelligence.json`, port 8099,
model id `qwen4-q4kxl-distributed`.

| Setting | Value |
|---|---|
| Weights | Unsloth UD-Q4_K_XL (experts 19.9 GiB, dense 2.5 GiB; ~47 GB on disk, extra download) |
| Placement | `"gpu": [0, 1]`, `"layer_split": "auto"`, `--resident-experts` |
| Context | 262,144, int8 KV |
| Drafter | MTP depth 2, lookup off |

**Why:** higher numerical fidelity than GSQ (KLD 0.041 vs 0.118 against BF16, MEASURED on the desktop with one card).
On one 16 GB card Q4_K_XL kept 4,335 of 10,240 expert slots (42 %) on the GPU [MEASURED]; two cards hold 90-100 % (planner) and
**all 10,240 at 262K** in the third-party report on 2x RTX 5070 Ti (Strata issue #8011, engine 0.1.74):
chat decode 244.7 tok/s, 4K prompt 3,809 tok/s, 16K prompt 6,534 tok/s. Not reproduced by us.

Note: on our six-task coding subset, with one card, both solved 6/6; GSQ took 28.1 min and Q4_K_XL 42.6 min
(MEASURED, MODEL-CARDS/ud-q4kxl.md). Pick this mode for fidelity-sensitive work, not by default.
