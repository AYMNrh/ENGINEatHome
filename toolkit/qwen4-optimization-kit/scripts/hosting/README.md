# Hosting templates

Run an operating mode (and optionally the gateway) as a background service. Full walkthrough:
[guides/hosting-openai-api.md](../../guides/hosting-openai-api.md). Nothing here changes drivers, power limits,
firewall rules or BIOS settings, and no key is ever printed or put on a command line.

| File | Platform | What |
|---|---|---|
| `new_api_key.py` | any | creates/appends a random key (`sk-local-...`) to a key file with owner-only permissions; prints nothing unless `--print` |
| `windows/register_tasks.ps1` | Windows | plan (default) / `-Register` / `-Unregister` two Task Scheduler tasks: `Qwen4-Mode` (`multi_serve.py supervise MODE`) and `Qwen4-Gateway`; start at log-on, no time limit, restart on failure, output to `<LogDir>\*.task.log` |
| `windows/qwen4.cmd` | Windows | manual control: `qwen4 up MODE`, `qwen4 switch MODE`, `down`, `status`, `gateway`, `stop-all`; edit the four paths at the top |
| `linux/qwen4-mode.service` | Linux | systemd unit for `multi_serve.py supervise`; `LimitMEMLOCK=infinity`, `KillMode=mixed` (TERM to the supervisor, which stops the engines and verifies release), bounded restarts, optional `MemoryMax` |
| `linux/qwen4-gateway.service` | Linux | systemd unit for the gateway (sandboxed, 512 MB cap) |
| `linux/qwen4.env.example` | Linux | `/etc/qwen4/qwen4.env`: paths only, no secrets |
| `linux/install_units.sh` | Linux | prints (default) or performs (`--apply`, root) the install steps |

Key files (create with `new_api_key.py`):

| File | Who uses it |
|---|---|
| `backend-key.txt` | the Strata servers require it; the gateway and the kit's tools send it |
| `client-keys.txt` | clients → gateway; one line per device, so one laptop can be revoked |
| `admin-keys.txt` | `POST /admin/mode` (mode switching) |

Order when stopping: engines first (`multi_serve.py down`, which verifies GPU memory release), then the supervisor,
then the gateway. `qwen4.cmd stop-all` and `systemctl stop qwen4-mode` both do this.
