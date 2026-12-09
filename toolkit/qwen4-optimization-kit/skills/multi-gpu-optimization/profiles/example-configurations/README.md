# Example mode files

Input for `scripts/launch/multi_serve.py`. Each file is one **operating mode**: which kit profile runs on which GPU(s),
on which port, under which model id, with which overrides, plus optional `stages` (e.g. a long-context ladder,
selected with `--stage N`). `${KIT}` is replaced by the kit folder. Every instance runs on `127.0.0.1`; put the gateway
in front for other machines.

| File | Mode | Instances | Status |
|---|---|---|---|
| `dual-gpu-independent-gsq.json` | `dual-fast` (A) | GSQ on GPU 0 → 8097 `qwen4-gsq-gpu0`; GSQ on GPU 1 → 8098 `qwen4-gsq-gpu1` | PROPOSED, not run on the target machine |
| `dual-gpu-balanced.json` | `single-fast` (B) | GSQ split over GPUs 0,1 → 8099 `qwen4-gsq-distributed` | PROPOSED |
| `dual-gpu-max-context.json` | `single-long` (C) | GSQ split, KV on the GPUs → 8099 `qwen4-gsq-long`; stages 256K / 512K / 1M | PROPOSED; 1M is an UNTESTED TARGET |
| `dual-gpu-max-intelligence.json` | `single-quality` (B') | UD-Q4_K_XL split → 8099 `qwen4-q4kxl-distributed` | PROPOSED; THIRD-PARTY speed evidence (Strata #8011) |
| `single-gpu-fast.json` | one card | the validated `desktop-gsq-fast` profile on GPU 1 → 8097 | profile VALIDATED on 1x 5070 Ti + 64 GB; re-check memory on 32 GB |
| `fast-agent-plus-reviewer.json` | D | GSQ coder on GPU 0 → 8097; Q4_K_XL reviewer on GPU 1 → 8098 (131K) | CONCEPTUAL; plan host RAM first |

Rules enforced by `multi_serve.py check` / `up`: no two instances of a mode share a GPU, ports are free, profiles exist,
the GPUs exist. Switching between modes is always `switch` (stop, verify release, start, roll back on failure).

Adapting: change `gpu` (e.g. put the display card's instance on the larger reserve), `port`, `model_id`, `override`
(any profile flag as `flag=value`, e.g. `max-context=131072`), `parallel` (batch slots). Validate with `check` and a
`--dry-run` before the first real start.
