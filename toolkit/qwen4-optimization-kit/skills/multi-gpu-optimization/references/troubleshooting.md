# Multi-GPU troubleshooting

Single-GPU problems (memory pressure, template issues, slow prefill, drafter acceptance) are covered in
[guides/troubleshooting.md](../../../guides/troubleshooting.md). These are the ones that appear with several cards.

| Symptom | Likely cause | Check | Fix |
|---|---|---|---|
| Only one GPU works in a "split" mode | run config has `"gpu": 0` or `"0,1"` (issue #8011) | engine log has no "layer split" line; `dual_gpu_verify.py --expect-split` fails | `"gpu": [0, 1]`, `"layer_split": "auto"` (the kit's `serve.py --gpu 0,1` writes this) |
| Wrong card used / instances swapped | CUDA order differs from `nvidia-smi` order | compare bus ids in the engine log with `nvidia-smi -L` | keep `CUDA_DEVICE_ORDER=PCI_BUS_ID` (the kit and Strata's serving layer set it); never pre-set `CUDA_VISIBLE_DEVICES` yourself |
| Second instance fails to load, first is fine | the GPU already holds another mode's or a stale process's memory | `nvidia-smi` per-GPU memory vs idle baseline; `multi_serve.py status` | `multi_serve.py down`, verify release; stop stale processes by their PID only |
| "Out of memory" on the display card only | desktop share larger than planned | `nvidia-smi` memory with the engine stopped | larger `--vram-reserve-mib` on that card, fewer layers there (`layer_split` number), or move the monitor |
| Load OK, crash on the first long prompt | KV or prefill buffers not in the plan | per-GPU memory during the request | smaller `--prefill`, KV window, or a smaller stage |
| Windows: engine dies or the desktop freezes when both cards load | commit limit reached (WDDM charges GPU memory to commit) | `Get-Counter '\Memory\Committed Bytes','\Memory\Commit Limit'` | run one mode with less host memory (split modes), smaller conversation caches; a larger page file is the owner's decision |
| Linux: allocation of pinned memory fails | memlock limit | `ulimit -l` in the service | `LimitMEMLOCK=infinity` (systemd unit in `scripts/hosting/linux/`) |
| Swap / page-file activity during decode | two processes' host memory exceeds RAM | watchdog log, `concurrent_bench.py` warning | resident experts, direct Engram, explicit conversation caches, smaller contexts, or a split mode instead of two instances |
| GPU 1 much slower than GPU 0 alone | narrower or chipset PCIe link, thermal or power limit | audit: link under load; temperatures; power limit | give it the role with nothing to stream (all experts resident); improve airflow; changes to power limits only with authorization |
| Both endpoints slow only when running together | shared CPU / RAM bandwidth / PCIe root / SSD (direct Engram) | stage 4 vs stage 3; CPU load; disk MB/s in `status_page.py` | fewer host experts (more on GPU); stagger heavy prefill; accept and document the interference |
| Split is slower than one card | the single card already held everything; hand-off cost | stage 3 vs stage 1 | use one card (`single-gpu-fast`) for that workload; the split is for capacity |
| Engine refuses a split with host experts on a later card, or refuses the compact format on several RTX 50 cards | engine safety checks (PRs #6986 / #7354 per an unverified 0.2.24 summary) | engine log | follow the message: more experts resident on the later card, or the non-compact format |
| Agent's turns become slow at random | session not pinned: turns land on the other backend and re-prefill | gateway `/admin/status` sessions; TTFT on long turns | use the pool alias with `X-Session-Id`, or an explicit backend id per agent |
| Requests hang behind each other | single-slot backend; queueing | gateway `/admin/status` queued count | expected: add a second backend (Mode A) or measured batch slots |
| Mode switch left a GPU occupied | a process outlived `down`, or a driver delay | `multi_serve.py status` shows memory above baseline | wait and re-check; stop the leftover process by PID; `switch` refuses to start until release is verified |
| Service restarts in a loop | the mode cannot start (missing file, port in use, memory) | `qwen4-mode.task.log` / `journalctl -u qwen4-mode` | the supervisor stops after 3 tries per instance; fix the cause, then restart the service |
| 401 from the gateway | missing / wrong client key | `curl -H "Authorization: Bearer $KEY" .../v1/models` | key from `client-keys.txt`; the gateway re-reads key files only at start |
| Connections from the LAN refused | bound to 127.0.0.1 (by design), or firewall | `netstat -an` / `ss -ltnp` | bind the **gateway** to the LAN/VPN address with keys set; keep the servers on 127.0.0.1 (see guides/remote-access.md) |
