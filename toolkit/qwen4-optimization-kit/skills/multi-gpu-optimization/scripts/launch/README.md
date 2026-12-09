# Launch (multi-GPU)

The launch scripts live in the kit, not in this skill, so a single copy serves both skills:

| Kit script | Multi-GPU features |
|---|---|
| `scripts/launch/serve.py` | `start` / `run` / `stop` / `status` of one Strata server from a profile. `--gpu 1` pins a card; `--gpu 0,1` writes `"gpu": [0, 1]` and `"layer_split": "auto"` (the issue #8011 workaround) or `--layer-split 20`; `--model-id`, `--parallel N` (batch slots), `--host`, `--api-key-file` (key passed via the environment). Refuses a GPU another kit instance uses; JSON PID file per port. |
| `scripts/launch/multi_serve.py` | operating modes from a mode file (`../../profiles/example-configurations/*.json`): `up`, `switch` (transactional, verifies per-GPU memory release, restores the previous mode on failure), `down`, `status`, `check`, `supervise` (service mode with bounded restarts). |
| `scripts/gateway/gateway.py` | optional OpenAI-compatible gateway on 8080: explicit backend ids, pool alias with session affinity, auth, queueing, cancellation, `POST /admin/mode`. |
| `scripts/hosting/` | Windows Task Scheduler and Linux systemd templates, `qwen4.cmd`, `new_api_key.py`. |

```bash
python scripts/launch/multi_serve.py check  skills/multi-gpu-optimization/profiles/example-configurations/dual-gpu-balanced.json
python scripts/launch/multi_serve.py up     skills/multi-gpu-optimization/profiles/example-configurations/dual-gpu-balanced.json --dry-run
python scripts/launch/multi_serve.py up     .../dual-gpu-balanced.json
python scripts/launch/multi_serve.py switch .../dual-gpu-independent-gsq.json
python scripts/launch/multi_serve.py down
```
