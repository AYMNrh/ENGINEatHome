# Troubleshooting

Format: **symptom**, then likely causes, then how to check and read the result, then a safe fix. "Engine log" means
`$LOG_DIR/<profile>.engine.log`; "server log" means `<profile>.server.log`.

---

### Model fails to load

- **Causes:**
  - a wrong path in the profile;
  - a conversion made by a different Strata version;
  - a corrupt download;
  - a geometry mismatch: shard 1 was passed instead of the trunk;
  - out of memory during allocation.
- **Check:**
  - `python scripts/launch/serve.py start <profile> --dry-run` lists missing files;
  - `python scripts/downloads/download_models.py --verify --models-dir $MODELS_DIR` re-hashes the downloads;
  - read the last 30 lines of the engine log.
- **Read:** "geometry" or "block_count" errors mean the trunk is missing or wrong, so run `convert_qwen4.py`. An
  allocation error means memory (see below).
- **Fix:** re-convert with the same Strata version you serve with, and keep `converted.sha256`.

### CUDA out of memory

- **Causes:**
  - other GPU apps;
  - `--vram-reserve-mib` too small;
  - too large a `--kv-resident` or `--prefill` chunk;
  - KV placed fully in VRAM at large context.
- **Check:** `nvidia-smi` before starting, compared with the profile's measured VRAM in its README.
- **Fix:** close GPU apps, raise `--vram-reserve-mib`, or keep `--kv-resident 20480`. Do not set `--kv-resident 0` at 1M:
  that pushed experts out and caused swapping.

### Windows commit exhaustion

- **Symptoms:** the engine crashes or returns 503 errors, the watchdog stops it, or "commit left" warnings appear.
- **Causes:** WDDM charges VRAM to commit, and pinned arenas and locked Engram are private commit. The desktop's
  background apps already committed 50-60 GiB.
- **Check:**
  - `Get-Counter '\Memory\Committed Bytes','\Memory\Commit Limit'`;
  - `scripts/hardware-detection/detect_hardware.py` (commit headroom);
  - `feasibility.py` (expected need).
- **Fix:**
  - `--ple-io direct` for the Engram (saves about 10 GiB);
  - a smaller-expert model (GSQ);
  - close idle heavy apps;
  - if you decide to, enlarge the page file.
  - Avoid `--resident-experts` on a busy Windows desktop.

### RAM watchdog activation

- **Causes:**
  - a real shortage;
  - a second job loaded another model copy;
  - a conversion or compile running at the same time (both happened during the campaign).
- **Check:** the watchdog CSV (available and commit over time), plus what else was running at that minute (`tasklist`,
  `ps aux --sort=-rss | head`).
- **Fix:** run one heavy job at a time. Never start a quality or KLD job while a server holds the model; see the case
  study in the skill references.

### Slow model loading

- **Causes:** a cold disk cache, an HDD or network drive, WSL's 9p bridge, or resident mode reading over 9p (it never
  finished in 15 minutes).
- **Check:** ready time in `serve.py` output; disk read rate in Task Manager or `iostat -x 1`.
- **Fix:** keep models on a local SSD; use native Windows instead of WSL; in WSL use arena mode or copy files into ext4.
  Typical ready times: 16-25 s (GSQ, Q6 mix), 54-91 s (Q4_K_XL desktop), 80-106 s (server IQ4_XS).

### Slow WSL filesystem access

- **Cause:** files on `/mnt/c` or `/mnt/f` go through 9p.
- **Check:** compare `dd if=/mnt/f/model.gguf of=/dev/null bs=16M count=200` against the same read from ext4.
- **Fix:** run Strata natively on Windows (3.6x faster start, 24-46 % faster prefill in our test).

### SSD paging (pagefile or swap activity)

- **Cause:** memory pressure. This is not the Engram's planned direct reads.
- **Check:**
  - Windows: `Get-Counter '\Paging File(_Total)\% Usage','\Memory\Pages Output/sec'`;
  - Linux: `vmstat 1` (`so` > 0 sustained).
- **Read:** sustained swap-out during inference means the run is invalid and the system is at risk.
- **Fix:** stop the job (the watchdog does it automatically), then reduce the footprint. Never benchmark through paging.

### Engram major page faults

- **Causes:** the Engram is mmapped and was evicted, or `--ple-io ram` without memlock, so it is not locked.
- **Check:**
  - engine log for "not locked";
  - Linux `pidstat -r -p <pid> 1` (majflt/s);
  - Windows: `\Process(strata)\Page Faults/sec`.
- **Fix:** run `ulimit -l unlimited` (Linux) and restart, or switch to `--ple-io direct`.

### Unexpectedly low token throughput

- **Causes:**
  - partial expert residency;
  - another GPU app;
  - a power or thermal limit;
  - PCIe link degraded (x8 or gen3);
  - prompt lookup or draft depth wrong for the workload;
  - VRAM over the WDDM cliff;
  - comparing against a different prompt length.
- **Check:**
  - engine log "expert cache N slots" and the decode hit rate;
  - `nvidia-smi --query-gpu=power.draw,power.limit,clocks.sm,pcie.link.gen.current,pcie.link.width.current --format=csv -l 1`
    under load;
  - the actual `prompt_tokens` in q4bench results.
- **Fix:** restore residency first, then drafting; compare like with like (same actual depth, same session).

### Low MTP acceptance

- **Causes:**
  - old MTP weights (use the 2026-12-07 layer);
  - a draft vocabulary that lacks the language you use (draft_vocab.bin);
  - depth too high for short or unpredictable output;
  - fresh long context.
- **Check:** q4bench rows carry `engine_timings.draft_n` and `draft_n_accepted`; compute accepted ÷ proposed and tokens
  per step.
- **Fix:**
  - lower `--spec`;
  - rebuild the MTP pack from the 1207 sidecar;
  - for non-Latin output, extend the draft vocabulary with Strata's `tools/draft_vocab.py --add cjk|cyrillic|arabic`.

### Empty responses after code fences

- **Cause:** Strata 0.1.74's serving layer dropped the answer when the reasoning ended with a closed code fence glued to
  the end-of-thinking tag.
- **Check:** `smoke_test.py` (`fence` check); `correctness.py` classifies PARSER vs MODEL empties.
- **Fix:** use the 0.1.77 serving layer (`terminal/` from v0.2.29) or newer.

### Tool-call parsing failures

- **Causes:** the serving layer and engine version mismatch; the client sends tools in an unexpected shape; the model
  wrote a call as plain text.
- **Check:** `smoke_test.py` (`tool`, `result`); look at `finish_reason` (should be `tool_calls`) and the raw content.
- **Fix:** use the serving layer from the same release as the engine. Model slips such as a call written as text happen
  occasionally: retries or agent-side validation help.

### Wrong inference endpoint

- **Causes:** another server already on the port (an old engine, a different profile), or a gateway that serves a
  different model.
- **Check:** `serve.py status`, `curl http://127.0.0.1:8097/v1/models` (model id), and the engine log's "session is up
  (engine X)" line.
- **Fix:** one port per server; `serve.py` refuses occupied ports. Label every benchmark with a run ID. One of our early
  baselines measured the same model twice because a wrapper script kept the old server on the port.

### GPU driver / kernel module mismatch (Linux)

- **Symptom:** "Failed to initialize NVML: Driver/library version mismatch".
- **Cause:** the driver packages were upgraded while the old kernel module was still loaded.
- **Fix:** reboot, or (with no GPU process running) `sudo modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia &&
  sudo modprobe nvidia nvidia_uvm`. Then re-apply the power limit. Consider holding driver packages.

### GPU memory not released after stopping an engine

- **Causes:** the engine child process survived its server wrapper, or a zombie holds a context.
- **Check:** `nvidia-smi` (process list and used memory); Windows `Get-Process strata`; Linux `pgrep -x strata`.
  `pgrep -x` matches the process name. Do not match on a command-line pattern, which can hit your own shell.
- **Fix:** `serve.py stop` kills the server **and its children** by PID. Kill any leftover by its PID only. Verify that
  VRAM returns to idle before starting the next job.

### Stale download completion markers

- **Cause:** a previous attempt left a file of the right size, or a ".done" marker, without a full checksum.
- **Check:** `download_models.py --verify`.
- **Fix:** trust only a full SHA256 match. The kit's downloader re-hashes before skipping and keeps per-chunk progress in
  `<file>.chunks`.

### Incorrect model conversion

- **Causes:** the wrong input (shard 2 instead of 1), a different tool version, an interrupted run.
- **Check:** `scripts/conversion/format_check.py` (types and bytes of every tensor vs the original and the published
  allocation); compare `converted.sha256` between machines.
- **Fix:** delete the partial output and re-run `convert_qwen4.py --run`.

### Unexpected context truncation

- **Causes:**
  - the client's own limit (OpenCode `limit.context`);
  - `--max-context` smaller than prompt plus generation;
  - the gateway's context setting;
  - a token count that differs from a character estimate.
- **Check:** the response's `usage.prompt_tokens` vs what you sent; `/v1/models` reports `max_model_len`.
- **Fix:** raise the client limit to the server's; leave generation headroom (prompt + max_tokens ≤ max context).
