# Hosting Qwen4 as an OpenAI-compatible API (one or two GPUs)

How to run the model as a long-lived local service that coding agents and scripts can call: launch, service set-up,
keys, gateway, health, restarts, logs, cancellation, GPU memory release, mode switching and rollback.

> The single-GPU server and its API were **validated** on our desktop (13/13 conformance checks against Strata 0.1.77).
> The gateway and the mode supervisor were tested against Strata's mock engine and read-only against a real server.
> Every **dual-GPU** mode remains **PROPOSED** until it passes the stages in
> [dual-5070ti-quickstart.md](dual-5070ti-quickstart.md) on the machine that runs it.

## Layout

```text
clients (OpenCode, scripts, a laptop over VPN)
        │  Bearer <client key>
        ▼
gateway 127.0.0.1:8080 (or the LAN/VPN address, keys required)      scripts/gateway/gateway.py
        │  Bearer <backend key>, session affinity, queue, cancel
        ├── 127.0.0.1:8097  qwen4-gsq-gpu0          GPU 0      ┐ mode dual-fast
        ├── 127.0.0.1:8098  qwen4-gsq-gpu1          GPU 1      ┘
        └── 127.0.0.1:8099  qwen4-gsq-distributed | qwen4-gsq-long | qwen4-q4kxl-distributed   GPUs 0+1
                                                   (single-fast | single-long | single-quality: one at a time)
```

The Strata servers always bind to `127.0.0.1`. Only the gateway is ever exposed beyond the machine, and only with keys.
The gateway is optional: on one machine with one agent you can point the client straight at 8097 or 8099.

## 1. Keys

```bash
python KIT/scripts/hosting/new_api_key.py SECRETS/backend-key.txt     # servers require it; gateway and tools send it
python KIT/scripts/hosting/new_api_key.py SECRETS/client-keys.txt     # one line per client device
python KIT/scripts/hosting/new_api_key.py SECRETS/admin-keys.txt      # mode switching
```

Keys are written with owner-only permissions and never printed (add `--print` once, on your own screen, to copy a
client key into that client's environment). The servers get their key through the environment (`STRATA_API_KEY`),
never on a command line, so it does not appear in process listings. Revoke a device: delete its line from
`client-keys.txt` and restart the gateway.

## 2. Manual launch

```bash
# a mode (one or two servers), in the background, with the backend key
python KIT/scripts/launch/multi_serve.py up MODES/dual-gpu-independent-gsq.json --api-key-file SECRETS/backend-key.txt
python KIT/scripts/launch/multi_serve.py status --api-key-file SECRETS/backend-key.txt
# the gateway, in a terminal (Ctrl+C stops it)
python KIT/scripts/gateway/gateway.py --config gateway.json
```

Windows shortcut: edit the paths at the top of `scripts/hosting/windows/qwen4.cmd`, then
`qwen4 up dual-fast`, `qwen4 switch single-long`, `qwen4 status`, `qwen4 down`, `qwen4 gateway`.

A single server without modes: `serve.py start profiles/<name>/profile.json --gpu 1 --port 8097 --model-id qwen4-gsq-gpu1 --api-key-file ...`
(`serve.py run ...` keeps it in the foreground).

## 3. As a service

### Windows: Task Scheduler

```powershell
powershell -ExecutionPolicy Bypass -File KIT\scripts\hosting\windows\register_tasks.ps1 -Kit KIT `
  -Mode MODES\dual-gpu-independent-gsq.json -BackendKey SECRETS\backend-key.txt -GatewayConfig gateway.json   # prints the plan
... -Register        # creates Qwen4-Mode and Qwen4-Gateway (start at your log-on, no time limit, restart on failure)
Start-ScheduledTask -TaskName Qwen4-Mode; Start-ScheduledTask -TaskName Qwen4-Gateway
```

- Tasks run as your user at log-on: CUDA under WDDM is most reliable in an interactive session.
- Logs: `KIT\logs\qwen4-mode.task.log`, `qwen4-gateway.task.log`, plus each engine's `<model id>.engine.log` and
  `.server.log`.
- **Stop with `qwen4.cmd stop-all`**: it runs `multi_serve.py down` (engines stopped, memory release verified) and then
  ends the tasks. Ending the task alone kills only the supervisor and leaves the engines running.
- Remove: `register_tasks.ps1 -Kit KIT -Unregister` (after `stop-all`).

### Linux: systemd

```bash
sudo sh KIT/scripts/hosting/linux/install_units.sh            # prints the steps
sudo sh KIT/scripts/hosting/linux/install_units.sh --apply    # installs units + /etc/qwen4/qwen4.env (edit it)
sudo systemctl enable --now qwen4-mode qwen4-gateway
journalctl -u qwen4-mode -f
```

The mode unit sets `LimitMEMLOCK=infinity` (pinned memory), sends SIGTERM to the supervisor only on stop
(`KillMode=mixed`) so it can stop the engines and verify GPU memory release, and gives up after 3 failed starts in
15 minutes. An optional `MemoryMax=` (commented) caps the whole mode: set it from a measured peak + 2 GiB.

## 4. The gateway

Config: copy `scripts/gateway/gateway.example.json`, replace the paths. Key fields: `host` (127.0.0.1 unless remote
clients need it), `port` 8080, key files, per-backend `max_concurrent` (1 = the server decodes one request at a time;
set it to the slot count only for servers started with `--parallel N`), `pools` (alias → backends, with session
affinity), `modes` (mode name → mode file + its backends), `initial_mode`.

What it guarantees:

- **Routing:** `model: "qwen4-gsq-gpu0"` → exactly that backend. `model: "qwen4-gsq"` → a pool member chosen once per
  session (header `X-Session-Id`, else body `user`, else a hash of the first system + user message) and kept for that
  session. Never per-request round-robin.
- **Honest concurrency:** requests beyond a backend's `max_concurrent` wait in a bounded queue; when it is full or the
  wait times out the client gets `503` with `Retry-After`. The gateway never makes one single-slot engine decode two
  requests at once.
- **Streaming and cancellation:** responses stream through unchanged; if the client disconnects, the gateway closes the
  upstream connection and Strata cancels the turn (tested with the mock engine; Strata documents the same).
- **Health:** every 15 s it checks each backend's `/health` and `/v1/models`; unhealthy backends get no new sessions.
- **Privacy:** it logs request metadata (time, model, backend, status, duration), never prompts or keys.

## 5. Health and monitoring

| Check | Command |
|---|---|
| Server alive | `curl -s http://127.0.0.1:8097/health` |
| Models served | `curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:8080/v1/models` |
| Engine state, queue, tok/s, cache reuse, draft acceptance | `curl -s -H "Authorization: Bearer $BACKEND_KEY" http://127.0.0.1:8097/metrics` |
| Mode, instances, per-GPU memory | `python KIT/scripts/launch/multi_serve.py status --api-key-file SECRETS/backend-key.txt` |
| Gateway sessions, queues, backends | `curl -s -H "Authorization: Bearer $ADMIN_KEY" http://127.0.0.1:8080/admin/status` |
| Dashboard on demand | `python KIT/scripts/monitoring/status_page.py` → <http://127.0.0.1:8770> (exits after 30 idle minutes) |
| Memory guard | `python KIT/scripts/monitoring/watchdog.py --pidfile KIT/logs/serve-8097.pid --pidfile KIT/logs/serve-8098.pid` |

## 6. Restarts

- The supervisor (`multi_serve.py supervise`) checks every 10 s that each instance of the mode is alive. A dead
  instance is restarted after 20/40/60 s backoff, **only after its GPU memory is verified back to the idle baseline**,
  at most 3 times; then it gives up and leaves the rest running.
- Task Scheduler / systemd restart the supervisor itself if it fails.
- Never restart in a tight loop: an engine that died from memory pressure will die again. Read
  `<model id>.engine.log` first.

## 7. Releasing GPU memory

`multi_serve.py down` (and `switch`) stops only the processes the kit started (PID files), then waits until every GPU
of the mode is back within 400 MiB of the idle baseline recorded before the first start. If memory does not come back,
it says so and refuses to start another mode. Never "fix" this by killing processes by name or pattern: find the PID
(`nvidia-smi --query-compute-apps=pid,used_memory --format=csv`) and stop that process.

## 8. Mode switching and rollback

```bash
python KIT/scripts/launch/multi_serve.py switch MODES/dual-gpu-max-context.json --api-key-file SECRETS/backend-key.txt
# or through the gateway (drains first: new requests get 503 until the switch is done)
curl -s -X POST -H "Authorization: Bearer $ADMIN_KEY" -H "Content-Type: application/json" \
     -d '{"mode": "single-long"}' http://127.0.0.1:8080/admin/mode
```

Transaction: mark switching → stop the current mode → verify release per GPU → start the new mode → health check. If the
new mode fails to start or to become healthy, its processes are stopped, release is verified again, and the **previous
mode is restarted**. If even that fails, the command says so plainly; nothing is left half-running. Through the gateway,
the active backends change only when the switch succeeds.

Long-context stages: `multi_serve.py switch MODES/dual-gpu-max-context.json --stage 1` (512K).

## 9. Client examples

All examples assume the gateway on `http://127.0.0.1:8080/v1` and a client key in `QWEN4_API_KEY`. For a server
without the gateway use its port (8097/8098/8099) and the backend key. Qwen4 thinks by default; send
`reasoning_effort: "off"` for fast answers, `"low"`/`"medium"`/`"high"` to think (the answer comes in `content`, the
reasoning separately in `reasoning_content`).

**curl**

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $QWEN4_API_KEY" -H "Content-Type: application/json" -H "X-Session-Id: demo-1" \
  -d '{"model": "qwen4-gsq", "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
       "max_tokens": 200, "reasoning_effort": "off", "stream": false}'
```

**Python (OpenAI SDK)**

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key=os.environ["QWEN4_API_KEY"])
stream = client.chat.completions.create(
    model="qwen4-gsq-gpu1",                       # explicit backend; or "qwen4-gsq" for the affinity pool
    messages=[{"role": "user", "content": "Explain pipeline parallelism in two sentences."}],
    max_tokens=300, stream=True,
    extra_body={"reasoning_effort": "off"},
    extra_headers={"X-Session-Id": "notebook-42"},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

Closing the stream early (`stream.close()` or leaving the loop and dropping the response) cancels the generation.

**PowerShell**

```powershell
$body = @{ model = "qwen4-gsq-distributed"; max_tokens = 200; reasoning_effort = "off"
           messages = @(@{ role = "user"; content = "List three uses of a layer split." }) } | ConvertTo-Json -Depth 5
$r = Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType "application/json" `
     -Headers @{ Authorization = "Bearer $env:QWEN4_API_KEY" } -Body $body
$r.choices[0].message.content
```

**JavaScript (Node 18+, fetch, streaming)**

```js
const res = await fetch("http://127.0.0.1:8080/v1/chat/completions", {
  method: "POST",
  headers: { "Content-Type": "application/json", Authorization: `Bearer ${process.env.QWEN4_API_KEY}`,
             "X-Session-Id": "js-demo" },
  body: JSON.stringify({ model: "qwen4-gsq", stream: true, max_tokens: 200, reasoning_effort: "off",
                         messages: [{ role: "user", content: "One sentence on KV caches." }] }),
});
const decoder = new TextDecoder();
for await (const part of res.body) {
  for (const line of decoder.decode(part, { stream: true }).split("\n")) {
    if (!line.startsWith("data: ") || line.includes("[DONE]")) continue;
    const delta = JSON.parse(line.slice(6)).choices?.[0]?.delta?.content;
    if (delta) process.stdout.write(delta);
  }
}
```

(For production code, buffer partial lines between chunks; this sketch assumes each chunk ends on a line boundary.)

## 10. Verify an endpoint

```bash
python KIT/scripts/validation/api_conformance.py --url http://127.0.0.1:8080 --model qwen4-gsq --api-key-file SECRETS/client-keys.txt
```

Models, chat, system prompt, streaming, reasoning on/off, tool calls and tool results, JSON mode, `max_tokens`,
malformed JSON, auth, cancellation, two concurrent requests isolated, context overflow refused. It reads the first key
in the file. All must pass before an agent is pointed at the endpoint.
