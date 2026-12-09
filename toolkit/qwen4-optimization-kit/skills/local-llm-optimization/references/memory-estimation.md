# Memory and disk estimation

## Generic formulas (any transformer / MoE)

```
weights_gpu   = dense + shared + drafter + (experts × resident_fraction)            # MoE
              = all weights                                                         # dense model, fully offloaded
kv_bytes/tok  = n_kv_layers × n_kv_heads × head_dim × 2 (K,V) × bytes_per_value     # + scales for quantized KV
kv_total      = kv_bytes/tok × populated_tokens        (capacity allocation may be larger: check the engine)
recurrent     = n_recurrent_layers × state_size × n_sequences                       # linear-attention / SSM layers
workspace     = 0.5-1.5 GiB (grows with prefill chunk and batch)
vram_needed   = os_share + weights_gpu + kv_gpu_window + recurrent + workspace + reserve
host_ram      = experts_not_on_gpu (if pinned) + kv_host + aux_tables (if locked) + process overhead (3-10 GiB)
win_commit    = host_ram + vram_used (WDDM charges GPU allocations to commit) + ~1 GiB
disk_peak     = downloads + converted outputs + intermediates (mixed shards, staging) + 10 GB headroom
```

Bytes per value: fp16/bf16 2; int8 ≈ 1.03 (scale per 64 values); q4_0 ≈ 0.53; fp8 1.

**Residency fraction** = (VRAM − OS share − reserve − dense − drafter − KV window − workspace) ÷ experts_size, clamped
to [0, 1]. Below ~20 % expect PCIe-bound decode. At 100 %, decode is VRAM-bandwidth-bound and precision becomes the
main lever.

**Decode ceiling** (rough): bandwidth ÷ bytes read per token. Per token an MoE reads the active experts of every layer +
all dense weights (+ KV cells attended). Speculative decoding multiplies by tokens-per-verify-step (2-3x).

## Qwen4-35B-A3B on Strata: calibrated constants

| Constant | Value | Source |
|---|---|---|
| KV int8 | ~10.6 KiB/token (2.58-2.66 GiB at 256K) | pinned KV measured on both machines |
| KV q4_0 | ~5.6 KiB/token (5.63 GiB at 1M) | server 1M runs |
| KV fp16 | ~21 KiB/token | +2.7 GB VRAM vs int8 at 256K |
| GPU overhead (dense, MTP, KV window, workspace) | 3.6-4.2 GiB (+ reserve) | 2080 Ti: 21.3 GB total with 16.25 GiB experts; 5070 Ti: 14.1 GB with 8.9 GiB experts |
| MTP compact pack | 0.83 GiB VRAM, 0.5 GB disk | |
| BF16 dense mix extra | +2.6 GiB VRAM (native copies for verification) | custom Q6 + BF16 |
| Arena mode RAM | experts + KV + ~4.5 GiB (+ Engram if `ram`) | GSQ 18.6 GiB WS, Q4_K_XL 26.4 GiB WS measured |
| Resident mode RAM | Engram (if `ram`) + KV + non-resident experts + ~9.5 GiB | IQ4_XS 21.6-23.1 GiB RSS; 1M 26.8 GiB |
| Windows OS VRAM share | ~1.9 GB (desktop, ~36 GPU apps, display on the GPU) | |
| WDDM cliff (16 GB card) | decode collapses above ~15.5 GB total | |

## Disk per profile (GB)

| Profile | Downloads | Conversion outputs | Peak | Final |
|---|---|---|---|---|
| GSQ IQ3_XXS desktop | 15.5 + 21.8 + 2.0 | trunk 15.05 + pack 1.87 + MTP 0.52 | ~57 | ~39 |
| UD-Q4_K_XL desktop | 24.7 + 21.8 + 2.0 | 24.1 + 0.8 + 0.5 | ~74 | ~47 |
| Custom Q6 + BF16 | 30.5 + 21.8 + 2.0 + 1.9 donor ranges | mixed shard 31.9 (temporary) + trunk 31.0 + pack 3.6 + 0.5 | ~123 | ~57 |
| UD-IQ4_XS server | 20.5 + 11.5 + 2.0 | 19.9 + 0.8 + 0.5 | ~55 | ~33 |

Hard links share space only within one filesystem; WSL virtual disks never shrink on their own.

## Validation

Estimates are ±10-15 %. Before trusting them: load-only test (start, read the engine's own placement lines: expert-cache
slots, KV streaming, locked/not locked, complement size), then one short request, then the watchdog-guarded benchmark.
