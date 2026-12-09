# Native Linux on Turing (RTX 2080 Ti, sm_75)

## What Turing changes

| Capability | Turing sm_75 | Consequence |
|---|---|---|
| BF16 tensor cores | **no** | BF16 tensors run through FP16 (`STRATA_BF16_TC=1`) or FP32 paths; BF16 mixes lose part of their benefit and some speed |
| FP8 | no | `--kv fp8` was emulated: -6 to -14 % prefill and worse tool accuracy |
| IQ1/IQ2/IQ3 expert kernels | slower per byte than IQ4_XS | GSQ decoded 4-12 % slower than IQ4_XS at identical settings |
| Memory bandwidth | 616 GB/s (2080 Ti) | about 0.7x the 5070 Ti; decode ceilings are lower |
| 22 GB (modded card) | holds all IQ4_XS experts | residency solved, so spend effort on drafting and correctness |

Kernel efficiency matters independently of model size. Two files with similar bytes per token can differ by 10 % or more
in decode because their formats map differently onto a GPU generation's integer and tensor units.

## Engine package

Use `strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda12.tar.gz` (CUDA 12.9 runtime, archs sm_60-120) with an R575+ driver.
Engine 0.1.77 vs 0.1.74 on this card: decode and prefill were unchanged (94.5 / 92.8 vs 94.2 / 92.5 tok/s without
speculation). Its value was the serving-layer fix, not speed.

Historical note: building the old PR engine from source needed CUDA 12.4 with gcc-13 for C, C++ and the CUDA host
compiler (gcc 15 objects failed to link), and `-DCMAKE_CUDA_ARCHITECTURES=75`. The release packages avoid this.

## Memlock

`--ple-io ram` and pinned arenas need `RLIMIT_MEMLOCK` unlimited. Without it, Strata maps the Engram but does not lock it
("PLE table loaded (not locked)") and decode pays page faults. One of our 1M runs silently ran unlocked: a script upload
overwrote the `prlimit` line. All runners now refuse to start without unlimited memlock.

```bash
ulimit -l                                   # must print: unlimited
sudo prlimit --pid $$ --memlock=unlimited:unlimited
# systemd service: LimitMEMLOCK=infinity
```

## Power capping

```bash
sudo nvidia-smi -pm 1          # persistence mode
sudo nvidia-smi -pl 175        # watts; resets at reboot unless a boot service sets it
```

| Limit | Decode 4K | Decode 29.5K | Prefill 29.5K | Mean draw | Decode per W |
|---|---|---|---|---|---|
| 175 W | 106.1 | 105.0 | 1,641 | 166 W | 0.63 |
| 200 W | 116.0 | 111.1 | 1,739 | 190 W | 0.58 |
| 225 W | 118.8 | 112.7 | 1,810 | 217 W | 0.52 |
| 250 W | 119.3 | 113.6 | 1,870 | 232 W | 0.49 |

These were short steps. Run a sustained thermal soak before any permanent change. Momentary power samples can read above
the cap (we saw 181-196 W at a 175 W limit); the average stays at the cap.

## Running as a service next to other workloads

The validated server ran Strata behind a gateway that unloads the model when idle, and used a guard for benchmarks. The
guard waits for zero active requests, stops the gateway, runs the job and **always** restores the gateway, even on errors
or SIGTERM. If you share the GPU between a production endpoint and experiments, build the same pattern:

- never force-kill production to start a test;
- give each test its own port and run ID;
- verify afterwards that production answers.

`scripts/benchmarking/guarded_run_linux.sh` is the benchmark side of that pattern.

## Driver updates

Unattended upgrades replaced the NVIDIA userspace libraries while the old kernel module was loaded. The result was
"Failed to initialize NVML: Driver/library version mismatch" and models failing to load. Fix by rebooting, or by
reloading the modules when no GPU process is running:

```bash
sudo modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia && sudo modprobe nvidia nvidia_uvm
```

Then re-apply the power limit. To prevent a recurrence, hold the driver packages (`apt-mark hold`) and upgrade them
deliberately.

## Useful commands

```bash
nvidia-smi --query-gpu=memory.used,power.draw,power.limit,pcie.link.gen.current,pcie.link.width.current --format=csv -l 2
free -m; vmstat 2            # si/so = swap in/out: should stay 0 during inference
grep -E 'locked|not locked|expert cache|KV streaming' "$LOG_DIR"/*.engine.log
```
