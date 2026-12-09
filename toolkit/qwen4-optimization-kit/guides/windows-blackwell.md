# Windows on an RTX 50-series (Blackwell sm_120)

## Native Windows beats WSL2

Same engine source, same configuration (UD-Q4_K_XL, learned profile, IQ4_NL Engram, MTP depth 2, INT8 KV 256K), back to back:

| | Native Windows | WSL2 (as root) |
|---|---|---|
| Start to ready | **91 s** (Engram locked in 20 s) | 330 s (Engram 88 s, arena over 9p) |
| Prefill 4.3K / 29K / 106K | **3,986 / 4,931 / 4,864** | 2,734 / 3,929 / 3,919 |
| Decode 4.3K / 29K / 106K | **159.0 / 154.5 / 144.0** | 147.4 / 150.4 / 128.8 |
| Host memory | 36.5 GB working set | 40.5 GB RSS + VM overhead |

Why WSL2 loses:

- **Model files on a Windows drive are reached through the 9p filesystem bridge**, which is very slow for large random
  reads. Strata's `--resident-experts` mode, which maps the model and reads experts in place, never became ready in
  15 minutes over 9p. The arena mode, which reads each file once, worked.
- WSL's default memlock limit is 64 KB, so nothing can be locked unless you run as root (`wsl -u root`, `ulimit -l unlimited`).
- WSL sees half the host RAM by default (`.wslconfig memory=`), and its VM adds overhead.
- Moving files into the WSL ext4 disk avoids 9p but duplicates tens of GB, and the virtual disk does not shrink by itself
  after deletes. Ours held 45 GB in a 107 GB file.

Use the native Windows package (`strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda13.tar.gz`). It needs no compiler, no CUDA
toolkit and no admin rights. The Python serving layer runs from a normal venv; `install_strata.py` sets it up.

## Engine 0.1.77 vs 0.1.74 on Blackwell

Same weights and settings:

- Prefill was **+27-40 %** (Q4_K_XL no-spec: 4,044 / 5,051 → 4,724-5,126 / 7,153-7,197 tok/s at 4.3K / 29K).
- Decode was unchanged within noise.
- 0.1.77's serving layer also fixes a bug where an answer whose reasoning ended in a closed code fence came back empty.

## WDDM: the two Windows-specific limits

1. **The VRAM cliff.** Windows and its apps took about 1.9 GB of the 16 GB card: browser, Discord, launchers, and the
   display on the same GPU. Decode collapsed when total use passed about 15.5 GB. Keep `--vram-reserve-mib 1024` on an
   interactive desktop. To free VRAM, drive the display from the CPU's integrated GPU, or disable hardware acceleration
   in apps you keep open.
2. **Commit.** WDDM charges the GPU allocation to system commit, and pinned memory is private commit. With a 100.8 GiB
   commit limit and about 50-60 GiB committed at rest, only 30-45 GiB were really available to the engine. See
   [memory-optimization.md](memory-optimization.md). Practical steps, each the user's decision:
   - close or stop idle heavy apps during long runs (ComfyUI, Docker Desktop, browsers with many tabs);
   - enlarge the page file (raises the commit limit; it does not add RAM);
   - prefer `--ple-io direct` for the Engram (saves about 10 GiB of commit).

## Profile choice on 16 GB + 64 GB

| Need | Profile |
|---|---|
| Agentic coding, maximum throughput | `desktop-gsq-fast` (288 / 271 tok/s) |
| Higher fidelity, good speed | `desktop-q4kxl` (207 / 203 tok/s) |
| Reference-like output, dedicated machine | `desktop-max-intelligence` |
| 300K-1M token documents, dedicated machine | `desktop-max-context` |

## Blackwell-specific notes

- Native BF16 and NVFP4 tensor cores. The Basalt engine's NVFP4 pack was the fastest decode measured on this card
  (260-274 tok/s at 4.3-29K with MTP) but had the lowest fidelity (KLD 0.066) and made a valid tool call on only 1 of 10
  replay turns. It is fast, but needs validation for agents.
- Strata's Windows CUDA 13 package covers sm_75/86/89/120.
- For building from source: MSVC 2022 Build Tools + CUDA 13.x, `-DCMAKE_CUDA_ARCHITECTURES=120`. It was not needed with
  the release packages.

## Run-to-run noise on an interactive desktop

The same desktop configuration varied 15-20 % between sessions. About 36 GPU-using apps, downloads and WSL shared the
machine. Within one session the spread was ±3-5 %. Compare configurations in the same session, alternate their order, and
repeat. Do not trust single-run differences under about 10 %.

## Useful commands

```powershell
nvidia-smi --query-gpu=name,memory.used,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv
Get-Counter '\Memory\Available MBytes','\Memory\Committed Bytes','\Memory\Commit Limit'
Get-Process strata | Select Id,WorkingSet64,PrivateMemorySize64
powershell -ExecutionPolicy Bypass -File scripts\monitoring\memwatch_windows.ps1 -LogDir $env:LOG_DIR
```
