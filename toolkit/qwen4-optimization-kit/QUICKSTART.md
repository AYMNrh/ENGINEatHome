# Quick start: clean machine to a working Qwen4 endpoint

About 30-90 minutes, mostly downloads. Every command is safe to re-run. Nothing here changes system settings unless a step
says so explicitly. Use your own folders: replace the example paths, and keep models on an SSD.

Windows commands are PowerShell; Linux commands are bash. Run them from the kit folder.

## 0. Choose your folders

```powershell
# Windows (PowerShell)
$env:QWEN4_HOME     = "D:\qwen4"                 # any SSD folder with ~80 GB free
$env:MODELS_DIR     = "$env:QWEN4_HOME\models"
$env:STRATA_RUNTIME = "$env:QWEN4_HOME\strata-0.1.77"
$env:LOG_DIR        = "$env:QWEN4_HOME\logs"
```

```bash
# Linux (bash)
export QWEN4_HOME=$HOME/qwen4
export MODELS_DIR=$QWEN4_HOME/models STRATA_RUNTIME=$QWEN4_HOME/strata-0.1.77 LOG_DIR=$QWEN4_HOME/logs
```

`python` below means Python 3.10 or newer (`py -3` on Windows if `python` is not on PATH).

## 1. Inspect the hardware (GPU, VRAM, RAM, disk)

Close games and GPU-heavy apps first, so VRAM in use reflects the normal desktop share.

```bash
python scripts/hardware-detection/detect_hardware.py --paths "$QWEN4_HOME" --json hardware.json
```

Read the output:

- **GPU and architecture.** `sm_120` is Blackwell and `sm_75` is Turing. Turing has no BF16 tensor cores.
- **VRAM.** Note the total and how much is already in use. Windows typically takes 1-2 GB of the card for the desktop.
- **RAM.** On Windows, the **commit headroom** is the number that matters. WDDM charges the GPU's allocation to commit, so a 64 GB machine with a 100 GB commit limit can still run out.
- **Disk.** The free space on an SSD. Do not use an HDD.
- **Driver.** The `CUDA` version the driver reports, needed in step 3.
- **PCIe.** At idle it can show gen1; it negotiates up under load.

## 2. Check what fits *before* downloading

```bash
python scripts/hardware-detection/feasibility.py --hardware hardware.json
```

This estimates the GPU expert residency, host RAM, Windows commit and peak disk for each validated profile, and prints the
footprint we actually measured next to each one. Pick a profile marked `OK`:

| Your GPU | Start with |
|---|---|
| 16 GB, Windows, 64 GB RAM | `desktop-gsq-fast` (coding speed), `desktop-q4kxl` (higher fidelity) |
| 22-24 GB | `server-iq4xs` (all experts on the GPU) |
| Anything else | read [HARDWARE-RECOMMENDATIONS.md](HARDWARE-RECOMMENDATIONS.md) ("Other GPUs") |

## 3. Driver and CUDA

You do **not** need the CUDA toolkit. The Strata package ships its CUDA runtime libraries; only the driver matters.

```bash
nvidia-smi        # top line: "CUDA Version" (or "CUDA UMD Version") must be >= 13.0 for the Windows cuda13 package
```

- **Windows:** use the `windows-cuda13` package. It needs an R580+ driver; we validated with 621.x.
- **Linux:** use the `linux-cuda12` package (CUDA 12.9 runtime, R575+; we validated with 580.x) or `linux-cuda13` (R580+).
- After a Linux driver update, reboot or reload the modules. A "Driver/library version mismatch" error means the
  userspace driver and the kernel module disagree; see [guides/troubleshooting.md](guides/troubleshooting.md).

## 4. Install Strata 0.1.77 (release v0.2.29)

```bash
python scripts/installation/install_strata.py --dest "$STRATA_RUNTIME"              # shows the plan
python scripts/installation/install_strata.py --dest "$STRATA_RUNTIME" --install    # downloads ~0.7-1.2 GB, verifies SHA256
```

This downloads the prebuilt engine for your OS (SHA256-verified) and the matching source archive, which provides `terminal/`:
the OpenAI-compatible server and the conversion tools. It then creates a Python venv and writes
`$STRATA_RUNTIME/runtime.json`, which the profiles read. Nothing outside that folder changes.

## 5. Download only the files your profile needs

```bash
python scripts/downloads/download_models.py --profile desktop-gsq-fast --models-dir "$MODELS_DIR"              # plan + disk check
python scripts/downloads/download_models.py --profile desktop-gsq-fast --models-dir "$MODELS_DIR" --download   # pinned, SHA256-verified, resumable
```

Each profile downloads exactly three files:

- **Shard 1 of the main model.** It holds the trunk and the experts.
- **One Engram table.** This is shard 2 of an Unsloth GGUF: Q8_0 for the desktop profiles, IQ4_NL for the server profiles.
- **The 2026-12-07 MTP draft layer.** This is the 2.0 GB Unsloth sidecar.

| Profile | Downloads |
|---|---|
| `desktop-gsq-fast` | 39 GB |
| `desktop-q4kxl` | 48 GB |
| `server-iq4xs` | 34 GB |
| `desktop-max-*` | 54 GB, plus range reads from the Q8_K_XL donor |

Interrupted downloads resume, and a file is accepted only after a full SHA256 match.

## 6. Convert for Strata

```bash
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model gsq-iq3xxs         # dry run: shows commands
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model gsq-iq3xxs --run
python scripts/conversion/convert_qwen4.py --models-dir "$MODELS_DIR" --model mtp-1207 --run
```

| Profile | `--model` |
|---|---|
| `desktop-gsq-fast` | `gsq-iq3xxs` |
| `desktop-q4kxl` | `ud-q4kxl` |
| `server-*` | `ud-iq4xs` |
| `desktop-max-*` | `mixq6` |

The conversion makes a byte-exact "trunk view" (`qwen4-35b-a3b-trunk40.gguf`) and a small pack (`pack-trunk40/`), then
packs the MTP drafter. It takes 5-15 minutes. Afterwards the downloaded shard 1 and the MTP sidecar are no longer needed;
delete them with `--delete-source` if you are short of disk.

### Folder layout after steps 5-6

```text
$MODELS_DIR/
  gsq-iq3xxs/ | ud-q4kxl/ | ud-iq4xs/ | mixq6/     qwen4-35b-a3b-trunk40.gguf  pack-trunk40/  converted.sha256
  engram/                                        Qwen4-35B-A3B-engram-Q8_0.gguf   or   ...-IQ4_NL.gguf
  mtp-1207-iq4nl/                                experts.bin dense.bin *.txt draft_vocab.bin
  hf/                                            downloaded originals (deletable after conversion)
```

## 7. Engram precision and placement

The Engram is Qwen4's 160M-row n-gram embedding table. The profiles already choose a sensible option; change it only if
memory forces you to. Details are in [guides/memory-optimization.md](guides/memory-optimization.md).

| Option | Size | When |
|---|---|---|
| Q8_0, `--ple-io direct` (read from the SSD) | 21.8 GB on disk, ~0 RAM | Windows desktops. It costs about 6 % decode but saves about 10 GiB of commit |
| IQ4_NL, `--ple-io ram` (locked) | 11.5 GB of RAM | Linux with a fixed RAM budget. Needs `memlock unlimited` (step 8) |
| `--ple-io mmap` | OS file cache | Only if nothing else competes for RAM; cold rows cause page faults |

## 8. Linux only: allow locking the Engram, and an optional power cap

The `server-*` profiles lock the Engram (`--ple-io ram`). That needs an unlimited memlock limit, otherwise the table is
silently not locked and decode suffers page faults. `serve.py` refuses to start in that case. Use one of:

```bash
sudo prlimit --pid $$ --memlock=unlimited:unlimited      # this shell only
# or, for a service: LimitMEMLOCK=infinity in its systemd unit
```

On the validated 2080 Ti we capped power at 175 W (`sudo nvidia-smi -pl 175`). That costs about 6-9 % decode versus 200 W
and much less heat. It is optional, it is a system change, and it resets at reboot unless you make it persistent. Decide
for your own card and cooling.

## 9. Launch

```bash
python scripts/launch/serve.py start profiles/desktop-gsq-fast/profile.json --dry-run    # check paths, show the command
python scripts/launch/serve.py start profiles/desktop-gsq-fast/profile.json              # port 8097 by default
```

On Linux, use a `server-*` profile instead. Ready usually takes 15-110 s. Then start the memory watchdog in a second
terminal. It stops only this server if RAM or commit runs out:

```bash
python scripts/monitoring/watchdog.py --pidfile "$LOG_DIR/serve-8097.pid" --log "$LOG_DIR/watchdog.csv"
```

Stop the server with `python scripts/launch/serve.py stop`. It stops only the server it started.

## 10. Test the endpoint

```bash
python scripts/launch/smoke_test.py --url http://127.0.0.1:8097
python scripts/benchmarking/verify_cache.py --url http://127.0.0.1:8097 --model qwen4-35b-a3b    # prefix-cache reuse
```

The smoke test checks:

- that the expected model answers;
- streaming;
- token usage;
- a parsed tool call;
- tool-result continuation;
- a code block after reasoning (the empty-answer bug fixed in Strata 0.1.77).

`ALL PASSED` means you can benchmark or connect clients. A manual request:

```bash
curl http://127.0.0.1:8097/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"reasoning_effort":"off"}'
```

Reasoning: `"reasoning_effort": "off" | "low" | "high"` (the chat template also accepts `chat_template_kwargs.enable_thinking`).

## 11. Measure your own speed (optional, recommended)

```bash
python scripts/benchmarking/q4bench.py --url http://127.0.0.1:8097 --label mine --out results.jsonl \
  --corpus "$STRATA_RUNTIME/src/engine/src" --depths 4096,32768 --tools --agent --agent-turns 6 --agent-chunk 3000 --agent-gen 4096
```

Compare with [benchmarks/LEADERBOARD.md](benchmarks/LEADERBOARD.md). Your numbers will differ with background load,
power limits and drivers. The method is in [benchmarks/METHODOLOGY.md](benchmarks/METHODOLOGY.md).

## 12. Connect OpenCode or another client

Any OpenAI-compatible client works: base URL `http://127.0.0.1:8097/v1`, model `qwen4-35b-a3b`, any API key. For
OpenCode, add a provider to `~/.config/opencode/opencode.json`:

```json
{
  "provider": {
    "local-qwen4": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Local Qwen4 (Strata)",
      "options": { "baseURL": "http://127.0.0.1:8097/v1", "apiKey": "local-only" },
      "models": {
        "qwen4-35b-a3b": { "name": "Qwen4 35B-A3B (local)", "reasoning": true, "tool_call": true,
                           "limit": { "context": 262144, "output": 32768 } }
      }
    }
  }
}
```

Then choose `local-qwen4/qwen4-35b-a3b` in OpenCode. The prompt cache serves one conversation at a time: a continued
conversation reuses its prefix (13.8K of 13.9K tokens, first token in about 0.1 s), while a branch rebuilds from scratch.
Agents that keep one conversation, as OpenCode does, benefit most.

## Next

- Switch profiles: `serve.py start <other profile> --replace`. It replaces only your own server on that port.
- Long documents, maximum fidelity, or other GPUs: [HARDWARE-RECOMMENDATIONS.md](HARDWARE-RECOMMENDATIONS.md).
- Something wrong: [guides/troubleshooting.md](guides/troubleshooting.md).
