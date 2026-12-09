#!/usr/bin/env python3
"""Desktop-side driver of the 2026-12-09 server GSQ-RCO investigation (stdlib only).

  campaign.py step ID STATE [DETAIL]           update one step on the status page (pending|running|done|skipped|failed)
  campaign.py server PHASE [ARGS...]            run bench/qwen4/server/gsq2/phase.sh PHASE under the server's GPU guard
                                                (gpuexec: waits for an idle gateway, pauses it, always restores it) and wait
  campaign.py swe LABEL NAME "ENV=... ENV=..."  serve config NAME on the server (phase.sh hold, GPU guard), tunnel it to
                                                127.0.0.1:18097 and run the six frozen SWE-bench tasks (desk_swe.sh) against it
Status: F:/q4lab/gsq2/status.json (served with the results by status_server.py).
"""
import json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
STATUS = Path('F:/q4lab/gsq2/status.json')
KEY = os.environ.get('HOMELAB_SSH_KEY', '')                 # path of the SSH key for the server
HOST = os.environ.get('HOMELAB_SSH', 'user@server')          # user@host of the server
SSH = ['ssh', '-i', KEY, '-o', 'IdentitiesOnly=yes', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=30', HOST]
G = '~/llm/q4lab/gsq2'
BASH = r'C:\Program Files\Git\bin\bash.exe'
STEPS = [
    ('prep_xxs', 'IQ3_XXS to the server', 'Copy the desktop\'s verified IQ3_XXS conversion (trunk + pack, 17 GB) over the LAN; sha256 check'),
    ('prep_iq3s', 'IQ3_S download + conversion (desktop)', 'Pinned download (16.6 GB, sha256), trunk view + pack with Strata 0.1.77 tools, format check'),
    ('probe', 'Memory probes', 'Load-only: VRAM, expert slots, GPU-resident KV for KV residency 20,480 / all, int8 / fp16'),
    ('identical', 'Identical-settings comparison', 'IQ4_XS, selective BF16, IQ3_XXS (later IQ3_S): depth 2, lookup off, int8 KV, 20,480 GPU KV cells; correctness + tool gate; 4.3K / 29K / 106K / 213K'),
    ('kvexp', 'GPU-resident KV experiment', 'GSQ with the whole 256K KV in VRAM (int8 / fp16) vs streamed, at long depth'),
    ('optimized', 'Optimized configurations', 'Each model with its own memory budget (drafter depth, KV placement and precision, lookup)'),
    ('swe_iq4', 'SWE-bench: IQ4_XS', 'Six frozen tasks, DSH harness, identical settings'),
    ('swe_xxs', 'SWE-bench: GSQ IQ3_XXS', 'Six frozen tasks, DSH harness, identical settings'),
    ('swap', 'Swap GSQ variants on the server', 'Remove IQ3_XXS (desktop copy kept), copy IQ3_S (server disk holds one GSQ at a time)'),
    ('iq3s', 'GSQ IQ3_S: probes, identical, optimized, KLD', 'Same protocol; runtime KLD on the 16-chunk Q8_K_XL reference'),
    ('swe_more', 'SWE-bench: IQ3_S / selective BF16', 'If their performance and memory results justify it'),
    ('long', '512K / 1M (conditional)', 'Only if the shorter depths show a meaningful advantage'),
    ('wrap', 'Restore, clean up, publish', 'Gateway verified, temporary artifacts removed, leaderboard + model cards'),
]


def load():
    try: return json.loads(STATUS.read_text())
    except Exception: return {'steps': {k: dict(title=t, desc=d, state='pending', detail='') for k, t, d in STEPS}, 'log': []}


def save(s):
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    s['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
    tmp = STATUS.with_suffix('.tmp'); tmp.write_text(json.dumps(s, indent=1)); os.replace(tmp, STATUS)


def step(k, state, detail=''):
    s = load(); st = s['steps'].setdefault(k, dict(title=k, desc='', state='pending', detail=''))
    st.update(state=state, detail=detail or st.get('detail', ''))
    st['t_' + state] = time.strftime('%H:%M:%S')
    s['log'] = (s.get('log', []) + [f'{time.strftime("%H:%M:%S")} {k}: {state} {detail}'.strip()])[-60:]
    save(s)


def note(msg):
    s = load(); s['log'] = (s.get('log', []) + [f'{time.strftime("%H:%M:%S")} {msg}'])[-60:]; s['current'] = msg; save(s)


def ssh(cmd, **kw):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, **kw)


def server(phase, *args):
    t0 = int(time.time()); unit = f'gsq2-{phase}-{t0}'
    q = ' '.join("'" + a.replace("'", "'\\''") + "'" for a in args)
    r = ssh(f'systemd-run --user --unit={unit} --collect python3 ~/llm/experiments/inkling-kernels/gpuexec.py {G}/phase.sh {phase} {q}')
    if r.returncode: raise SystemExit(f'launch failed: {r.stderr.strip()}')
    note(f'server phase {phase} {" ".join(args)} started (gateway paused while it runs)')
    time.sleep(5)
    server_wait(unit, phase)
    out = ssh(f'grep "^PHASE_DONE {phase} " {G}/progress.txt | tail -1').stdout.split()
    done = bool(out) and out[-1].isdigit() and int(out[-1]) >= t0
    gw = ssh('systemctl is-active engineathome-api; nvidia-smi --query-gpu=power.limit --format=csv,noheader').stdout.split()
    note(f'server phase {phase} finished; gateway {gw[0] if gw else "?"}, power limit {" ".join(gw[1:])}')
    return done


def swe(label, name, env):
    t0 = int(time.time()); unit = f'gsq2-hold-{t0}'
    ssh(f'rm -f {G}/release.{name} {G}/hold.{name}')
    r = ssh(f"systemd-run --user --unit={unit} --collect python3 ~/llm/experiments/inkling-kernels/gpuexec.py {G}/phase.sh holdm {name} {env}")
    if r.returncode: raise SystemExit(f'launch failed: {r.stderr.strip()}')
    note(f'SWE {label}: waiting for the server to load {name}')
    while not ssh(f'cat {G}/hold.{name} 2>/dev/null').stdout.strip():
        if ssh(f'systemctl --user is-active {unit}').stdout.strip() != 'active': raise SystemExit('hold phase ended before ready')
        time.sleep(15)
    tun = subprocess.Popen(SSH[:1] + ['-N', '-L', '18097:127.0.0.1:8097'] + SSH[1:], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(5)
        note(f'SWE {label}: server ready, running the six tasks through the tunnel')
        env_d = dict(os.environ, REPO=str(REPO).replace('\\', '/'), PORT='18097', DROPCACHE='1')
        log = Path(f'F:/q4lab/agent-eval/batch-{label}.log')
        with open(log, 'w') as f:
            subprocess.run([BASH, str(HERE.parent.parent / 'gsq/swe/desk_swe.sh').replace('\\', '/'), label], env=env_d, stdout=f, stderr=subprocess.STDOUT)
    finally:
        ssh(f'touch {G}/release.{name}')
        tun.terminate()
    server_wait(unit, name)
    note(f'SWE {label}: done')


def server_wait(unit, name):
    while ssh(f'systemctl --user is-active {unit}').stdout.strip() == 'active': time.sleep(15)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'step': step(sys.argv[2], sys.argv[3], ' '.join(sys.argv[4:]))
    elif cmd == 'note': note(' '.join(sys.argv[2:]))
    elif cmd == 'server': server(sys.argv[2], *sys.argv[3:])
    elif cmd == 'swe': swe(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == 'init': save(load())
    else: raise SystemExit(__doc__)
