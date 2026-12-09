# Remote access: using the GPU machine from a laptop

The model runs on the GPU machine ("host"); you code on a laptop. Choose the narrowest exposure that works.

**Never** forward a router port to an inference endpoint, and never expose one without authentication. A local LLM
endpoint executes arbitrary prompts on your hardware and, with tools enabled in clients, can be steered into running
commands on whoever's machine consumes the output.

| Option | Reachable from | Needs | Use when |
|---|---|---|---|
| Localhost only (default) | the host itself | nothing | you code on the host |
| SSH tunnel | anyone with an SSH login to the host | SSH server on the host | occasional use, strongest isolation |
| Tailscale (or another WireGuard VPN) | your own devices on your tailnet | Tailscale on both; gateway with keys | daily laptop use, at home or away |
| LAN | every device on the local network | gateway with keys; firewall rule scoped to the LAN | a trusted home network, no VPN |
| Reverse proxy with TLS | whatever the proxy allows | proxy + certificates + keys (+ VPN) | several users, central logging; still not on the public internet |

In every remote case **only the gateway** listens beyond 127.0.0.1; the Strata servers (8097/8098/8099) stay on
loopback. The gateway refuses to start on a non-loopback address without a client key file, and `serve.py` refuses a
non-loopback `--host` without `--api-key-file`.

## 1. Localhost only

Defaults: servers on `127.0.0.1:8097-8099`, gateway (optional) on `127.0.0.1:8080`. Nothing else to do.

## 2. SSH tunnel (no change on the host)

```bash
ssh -N -L 8080:127.0.0.1:8080 user@gpu-host        # laptop: http://127.0.0.1:8080/v1 now reaches the host's gateway
```

Windows 10/11 ships an OpenSSH server (an optional feature: the owner's decision to enable). Keys, not passwords.

## 3. Tailscale

1. Install Tailscale on the host and the laptop, sign in to the same tailnet.
2. Find the host's tailnet address: `tailscale ip -4` (a 100.x.y.z address) or its MagicDNS name.
3. Gateway config: `"host": "<the host's tailnet address>"` (not `0.0.0.0`), `client_keys_file` set. Restart the gateway.
4. Restrict who can reach it with Tailscale ACLs (only your devices, only port 8080), if the tailnet has other members.
5. Laptop: `QWEN4_API_KEY=<one line from client-keys.txt>`, base URL `http://<host tailnet name>:8080/v1`.

Traffic is encrypted by WireGuard; the API key still decides who may use the model. Give each laptop its own key line.

## 4. LAN

Gateway `"host"`: the host's LAN address (e.g. `192.168.1.20`), keys set. Then a firewall rule limited to the local
subnet (the owner applies these; nothing in the kit changes firewall settings):

Windows (admin PowerShell):

```powershell
New-NetFirewallRule -DisplayName "Qwen4 gateway (LAN)" -Direction Inbound -Protocol TCP -LocalPort 8080 `
  -RemoteAddress LocalSubnet -Profile Private -Action Allow
```

Linux (ufw):

```bash
sudo ufw allow from 192.168.1.0/24 to any port 8080 proto tcp
```

Traffic on a LAN is unencrypted HTTP: keys and code travel in clear text. Prefer Tailscale or an SSH tunnel on any
network you do not fully control.

## 5. Reverse proxy (optional)

Put Caddy or nginx in front of the gateway for TLS and access logs. Keep the gateway on 127.0.0.1 and let the proxy
listen on the tailnet or LAN address. Disable proxy buffering for streaming (`proxy_buffering off;` in nginx; Caddy
streams by default) and raise read timeouts to ≥ 30 minutes for long generations. Keep the API key check in the
gateway even if the proxy adds its own authentication.

## 6. Example: laptop + GPU host

```text
laptop (OpenCode)  ──Tailscale──▶  host 100.x.y.z:8080  gateway (client keys)
                                         ├─ 127.0.0.1:8097 qwen4-gsq-gpu0   (GPU 0)
                                         └─ 127.0.0.1:8098 qwen4-gsq-gpu1   (GPU 1)
```

Host: mode `dual-fast` as a service ([hosting-openai-api.md](hosting-openai-api.md)), gateway with
`"host": "100.x.y.z"`. Laptop: OpenCode config from [opencode-integration.md](opencode-integration.md) with
`"baseURL": "http://gpu-host:8080/v1"` (MagicDNS name) and `{env:QWEN4_API_KEY}`.

Check from the laptop:

```bash
curl -s -H "Authorization: Bearer $QWEN4_API_KEY" http://gpu-host:8080/v1/models
curl -s http://gpu-host:8080/v1/models          # must be refused (401)
curl -s http://gpu-host:8097/v1/models          # must not connect at all (servers are loopback-only)
```

The coding agent's tools (shell, file edits) run on the **laptop**; only prompts and answers cross the network.

## Checklist

- [ ] Servers on 127.0.0.1; only the gateway on a VPN or LAN address.
- [ ] Client keys per device; admin key different from client keys; key files owner-only.
- [ ] No router port forwarding; no `0.0.0.0` bind on a machine with a public interface.
- [ ] Firewall rule (if any) limited to the LAN subnet or the VPN.
- [ ] `401` without a key verified from another device.
