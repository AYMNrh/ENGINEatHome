# Memory optimization: expert placement, Engram and memory accounting

## Where the bytes go (Strata, Qwen4)

| Item | Where | Size (examples) |
|---|---|---|
| Dense weights + small converted tensors (pack) | GPU | 2.3-3.4 GiB |
| MTP draft layer (compact iq4_nl pack) | GPU | ~0.83 GiB VRAM (0.5 GB on disk) |
| KV window (`--kv-resident 20480` cells per QSA layer) + workspace | GPU | ~1 GiB |
| **Expert cache** (`--expert-cache auto`) | GPU | everything left after the above and `--vram-reserve-mib` |
| Experts not on the GPU | pinned RAM (arena) or read in place (resident mode) | experts total minus the cached part |
| Full KV beyond the GPU window | pinned RAM | INT8 ~2.6 GiB at 256K; Q4_0 ~5.6 GiB at 1M |
| Engram table | RAM (locked), OS cache (mmap) or SSD (direct) | 10.7-20.3 GiB |

## Expert placement options

| Mode | Flag | How it works | Measured where |
|---|---|---|---|
| **GPU-resident** | (expert cache large enough) | all 10,240 (layer x expert) slots on the GPU; decode is bandwidth-bound | server IQ4_XS: 10,240/10,240 |
| **Dynamic expert cache + arena** | `--expert-cache auto` (default) | hot experts on the GPU; the full expert set pinned in RAM (the "arena"); misses copied over PCIe | desktop: 42-79 % resident, 88-99 % hit rate |
| **Resident mode** | `--resident-experts` | RAM keeps only the experts the GPU does *not* cache (the "complement"); the rest are read from the file in place | server: 1.59 GiB complement |
| CPU experts (llama.cpp `-ot ...exps=CPU`) | engine-specific | experts computed by the CPU | 1.5-2.8x slower than Strata in our tests |

**Expert profiles** rank (layer, expert) pairs so the cache keeps the most-used ones. A uniform profile treats all experts
equally. A learned profile (recorded from a real workload with `--expert-profile-save`, built with Strata's
`tools/make_profile.py`) raised the desktop decode hit rate from 87-91 % to 95.5-96.2 % and gave the best agent decode
(215 vs 168-196 tok/s), though depth tests stayed within noise. The kit ships both
(`profiles/common/expert-profile-*.bin`; the learned one came from coding-agent traffic). When every expert is resident,
the profile does not matter.

**PCIe matters when residency is partial.** On the desktop's PCIe 5.0 x16 link, expert traffic averaged 14-24 GB/s with
47 GB/s peaks. On PCIe 3.0 the same miss rate would cost about 3x more time. Check the negotiated link under load:
`nvidia-smi -q -d PCIE`. An idle card may report gen1.

**Why residency matters more on some hardware.** If a GPU can hold the whole expert set, decode is limited by VRAM
bandwidth only, and residency is solved. If it cannot, every miss costs a PCIe transfer per token, and a format that fits
10-30 % more experts can beat a "better" format by 20-30 %. That is exactly what happened with GSQ IQ3_XXS vs Q4_K_XL on
the 16 GB card.

**`--vram-reserve-mib`** leaves headroom for other GPU users. 1024 MiB is safe on a desktop (browser video, compositor).
512 MiB bought +5-6 % decode for the custom Q6 mix but is only safe on a dedicated GPU. On Windows, total VRAM use above
about 15.5 GB of a 16 GB card made decode collapse: WDDM starts paging GPU memory.

## Engram: what it is and how to place it

The Engram is a per-layer n-gram embedding: each token looks up rows of a 128 x 160M table, keyed by recent tokens. The
reads are small and scattered, a few rows per token, and the whole table is touched over time.

| Precision | Size | RMSE vs BF16 | Effect measured |
|---|---|---|---|
| BF16 | 38.1 GiB | 0 | not tested (no disk to justify it) |
| Q8_0 | 20.3 GiB | 0.005 | reference-quality |
| Q5_1 | 14.3 GiB | 0.038 | |
| IQ4_NL | 10.7 GiB | 0.076 | about +0.001-0.002 KLD on Q4/GSQ weights (2-3 % of their error); same top-1; PPL ratio 0.9994 |

| Placement | Flag | Pros | Cons |
|---|---|---|---|
| Locked RAM | `--ple-io ram` | fastest lookups, no faults | the table counts against physical RAM (and Windows commit); Linux needs memlock unlimited |
| Memory-mapped | `--ple-io mmap` | no pinned memory | cold rows page-fault from disk; other file I/O can evict it |
| **Direct read-only SSD** | `--ple-io direct` | about 0 RAM; 4 KiB reads straight from the file | about 6 % decode in our test (Q4_K_XL: 185-190 vs 197-202 tok/s); needs an SSD |

On the 64 GB Windows desktop, `direct` with the Q8_0 table saved about 10 GiB of commit and RSS. That is what made the
higher-fidelity profiles fit, so it is the desktop default. On the Linux server, the IQ4_NL table locked in RAM is the
default, since RAM is enough and lookups are free.

### Read-only SSD lookups are not paging

Direct Engram reads are planned I/O from a read-only file: they never write, never evict your working set and do not
grow with memory pressure. **Pagefile or swap activity** is the OS pushing memory out because RAM ran out. It writes,
evicts other programs and gets worse under load. Our Windows runs recorded **0 pages written to the pagefile** while the
Engram was read directly at 15-31 GiB per session (mostly the expert arena load at start). Monitor both separately:

- Windows: `Get-Counter '\Memory\Pages Output/sec','\Paging File(_Total)\% Usage'` (pagefile writes) versus the engine
  process's read bytes. `Pages Output/sec` also counts modified mapped files, so check the pagefile usage too.
- Linux: `vmstat 1` (`si`/`so` = swap in/out) versus `iostat -x 1` or the disk read counters (Engram reads).

### Diagnosing Engram page faults (llama.cpp and mmap)

On the server with llama.cpp and an mmap Engram, a cold page cache gave 26.5 tok/s with 1,725 major faults and 16.6 GB
read, against 76.5 tok/s warm with 0 faults. A test that repeats the same text keeps the rows cached and hides this. Look
for:

- Linux: `pidstat -r -p <pid> 1` (`majflt/s`), `/proc/<pid>/stat` field 12, `vmstat` `bi`.
- Windows: `Get-Process -Id <pid> | Select PagedMemorySize64,PrivateMemorySize64` together with `\Process(strata)\Page Faults/sec`.

Fix: lock the table (`--ple-io ram` with memlock unlimited), read it directly (`direct`), or use the 4-bit table.

## Memory accounting by OS

### Windows: commit is the limit

- WDDM charges the GPU allocation (about 14-15 GB here) to **system commit**.
- Pinned arenas and locked Engram are **private commit**.
- The commit limit is RAM plus the page file (100.8 GiB on the 64 GB desktop). An interactive desktop already had 47-61
  GiB committed at rest.
- So a model can "fit in 64 GB of RAM" and still fail. Examples: Q6_K_XL's resident mode was commit-limited to about
  6 GiB of complement, with decode 34-44 tok/s and three crashes. Production Q4_K_XL peaked at 94.7 of 100.8 GiB.
- `--resident-experts` is a poor fit on Windows with a full desktop: its complement competes for the little commit left.
  The arena (default) worked better.
- No admin rights are needed: Strata pins memory with `VirtualLock`/`cudaHostRegister`. Windows refuses large pages
  (error 1450), so it uses 4 KB pages.
- Monitor with `scripts/monitoring/memwatch_windows.ps1`, or `watchdog.py`, which stops only your server. The campaign
  stopped engines below 2.5 GiB available or 1.5 GiB commit headroom.

### Linux: physical RAM and memlock

- Locked memory is physical. `ulimit -l` must be unlimited, or the Engram is mapped but **not locked**: Strata logs "PLE
  table loaded (not locked)". This silently happened once in our campaign and inflated page faults; the runners now refuse
  to start without it.
- Swap is the failure mode. Treat any sustained swap-out during a run as a failed run.
- A 32 GB server ran IQ4_XS at 256K with 21.6-23.1 GiB engine RSS. 1M with Q4_0 KV needed 26.8 GiB and left 4.1 GB.

## Never load two copies

The worst incident of the campaign: a quality (KLD) job started a second engine while the benchmark server was still
loaded. Two model copies on a 32 GB machine swapped about 30 GB over 66 minutes. Rules:

1. One model resident at a time. Stop the server, verify release (no engine process, GPU memory back to idle, enough
   available RAM), then start the next job.
2. Check the memory budget before every load.
3. Run a watchdog that stops the job on low memory or sustained swap.
4. Clean up in an `EXIT`/`TERM` trap, by PID.

`scripts/benchmarking/guarded_run_linux.sh` implements all four. Full case study:
[skills/local-llm-optimization/references/case-study-kld-swap.md](../skills/local-llm-optimization/references/case-study-kld-swap.md).

## Quick estimates

`scripts/hardware-detection/feasibility.py` encodes the calibrated model. In short:

- **VRAM:** OS share + about 3.6-4.2 GiB (dense, MTP, KV window, workspace) + reserve + experts × resident fraction.
- **RAM, arena mode:** all experts + KV + about 4.5 GiB (+ the Engram if locked).
- **RAM, resident mode:** Engram (if locked) + KV + non-resident experts + about 9.5 GiB.
- **Windows commit:** RAM above + the VRAM in use + about 1 GiB.
