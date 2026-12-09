# Scripts

Every script prints its usage with `--help`. Python scripts need **Python 3.10+ and only the standard library**, except
where the table says otherwise. Anything that downloads or changes files is **plan-only or dry-run by default**; add the
flag shown to act. None of them stores credentials. Pass tokens or keys through the environment (`HF_TOKEN`) or a key
file, never on the command line.

| Folder | Script | What | Default / act flag |
|---|---|---|---|
| hardware-detection | `detect_hardware.py` | GPU, VRAM, driver, PCIe, RAM, commit, swap, memlock, disks, toolchains | read-only |
| hardware-detection | `feasibility.py` | memory, commit and disk estimate per validated profile | read-only |
| installation | `install_strata.py` | Strata v0.2.29 engine + serving layer + venv + `runtime.json`, SHA256-verified | plan / `--install` |
| downloads | `download_models.py` + `models.json` | exactly the files a profile needs, pinned and SHA256-verified, resumable | plan / `--download`; `--verify` |
| downloads | `pdl.py` | parallel ranged download with per-chunk resume, deadlines and retries | used by the above |
| conversion | `convert_qwen4.py` | trunk view + pack (+ custom Q6 + BF16 mix, + MTP pack) | dry run / `--run`; `--delete-source` |
| conversion | `mix_gguf.py` | mixed-precision GGUF from two GGUFs (HTTP range or local) with a provenance manifest | `--dry` available |
| conversion | `format_check.py` | does conversion preserve every tensor type and byte? | read-only |
| conversion | `gguf_breakdown.py` | experts / dense / Engram / MTP sizes from a GGUF header (URL or file) | read-only |
| conversion | `build_native_dense.py`, `selective_server_pack.py` | selective-BF16 server packs (experimental; need llama.cpp `gguf-py` + NumPy) | writes into the given folder |
| conversion | `to_llama.py` | rejoin a split trunk for llama.cpp scoring | |
| launch | `render_profile.py` | profile template → concrete Strata config (`--override spec=4`) | read-only unless `--out` |
| launch | `serve.py` | start / run / stop / status by PID file; `--gpu 1` or `--gpu 0,1` (layer split), `--model-id`, `--parallel`, `--host` + `--api-key-file`; refuses occupied ports and GPUs | `start --dry-run` |
| launch | `smoke_test.py` | 1-minute correctness gate (models, plain, stream, usage, tool, result, code fence) | read-only |
| monitoring | `watchdog.py` | stop exactly the watched process tree(s) (several `--pid`/`--pidfile`, `--stop newest` or `all`) on low RAM, low commit or sustained swap | `--observe-only` available |
| monitoring | `memwatch_windows.ps1` | Windows telemetry CSV + engine stop on low RAM or commit (by process name) | runs until `<LogDir>\memwatch.stop` exists |
| benchmarking | `q4bench.py` | prefill / decode / TTFT at real depths, needles, tool test, agent replay, telemetry (`Q4BENCH_API_KEY` for keyed endpoints) | read-only (HTTP) |
| benchmarking | `correctness.py` + `qeval.py` | full correctness gate + 24 IF / 20 code / 32 tool cases | read-only (HTTP) |
| benchmarking | `verify_cache.py` | prefix-cache reuse: continued vs branched conversation | read-only (HTTP) |
| benchmarking | `equiv.py` | deterministic output equivalence between drafters | read-only (HTTP) |
| benchmarking | `draft_ab.py` + `draft_ab_report.py` | MTP depth × prompt-lookup A/B, two opposite-order passes, promotion rule | `--dry-run` available |
| benchmarking | `runtime_kld.py`, `cut_kld_base.py`, `make_corpus.py` | KLD of the engine's own logits vs a llama.cpp reference | needs NumPy; run with no other engine loaded |
| benchmarking | `guarded_run_linux.sh` | the safe Linux runner: release-verified KLD, pre-load budget, RAM / swap guards, trap cleanup | Linux only |
| benchmarking | `tamper_check.py` | flag test-file edits in agent patches | read-only |
| launch | `multi_serve.py` | operating modes over one or more GPUs: `up`, transactional `switch` (release verified, rollback), `down`, `status`, `check`, `supervise` (service) | `up --dry-run`, `check` |
| gateway | `gateway.py` + `gateway.example.json` | optional OpenAI-compatible gateway (8080): per-backend ids, sticky pool alias, auth, bounded queue, streaming, cancellation, `/admin/mode` | binds 127.0.0.1 unless keys are set |
| hosting | `new_api_key.py` | random key into an owner-only key file; never printed by default | writes the given file |
| hosting | `windows/register_tasks.ps1`, `windows/qwen4.cmd` | Task Scheduler tasks for the mode supervisor and gateway; manual control | plan / `-Register` |
| hosting | `linux/*.service`, `install_units.sh`, `qwen4.env.example` | systemd units (memlock, clean stop, bounded restarts) | plan / `--apply` |
| monitoring | `status_page.py` | on-demand local dashboard (GPUs, host, backends, gateway); exits when idle | read-only |
| validation | `api_conformance.py` | 13-14 OpenAI-API checks incl. tools, JSON mode, auth, cancellation, isolation, overflow | read-only (HTTP) |
| validation | `dual_gpu_verify.py` | which GPU actually works per endpoint; `--expect-split` | read-only (HTTP + nvidia-smi) |

Multi-GPU helpers that belong to the method (topology audit, per-GPU memory planner, solo-vs-together benchmark) are in
[../skills/multi-gpu-optimization/scripts/](../skills/multi-gpu-optimization/SKILL.md).

Typical order: detect → feasibility → install → download → convert → serve → smoke test → watchdog → benchmark.
[QUICKSTART.md](../QUICKSTART.md) walks through it with copy-paste commands.
