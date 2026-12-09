#!/usr/bin/env python3
"""Run one operating MODE (one or more Strata servers on specific GPUs) and switch modes transactionally.

A mode file lists instances: profile template, GPU(s), port, model id, flag overrides. Examples:
skills/multi-gpu-optimization/profiles/example-configurations/*.json.

  python multi_serve.py up     MODE.json [--stage N] [--api-key-file KEY] [--host 127.0.0.1] [--dry-run]
  python multi_serve.py switch MODE.json [...]      stop the current mode, verify GPU memory is released, start MODE;
                                                     on failure stop MODE, verify release again and restore the old mode
  python multi_serve.py supervise MODE.json          service mode: bring MODE up (if not running), restart an instance
                                                     that dies (3 tries, backoff), stop everything on TERM/Ctrl+C
  python multi_serve.py down                         stop the current mode's instances (only those we started)
  python multi_serve.py status                       mode, instances, health, per-GPU memory
  python multi_serve.py check  MODE.json             validate the file: GPU overlaps, port clashes, missing files

Guarantees (the multi-GPU safety rules):
  * Instances inside one mode never share a GPU, and a mode never starts while another mode's instances run.
  * GPU memory is verified released (per GPU, against the idle baseline recorded before the first start) before the
    next mode loads; "process exited" is not taken as "memory free".
  * Only PIDs this kit started are ever stopped (PID files written by serve.py).
  * State: <LOG_DIR>/multi-mode.json (current mode file, instances, per-GPU idle baseline).
Standard library only; uses serve.py and nvidia-smi.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serve  # noqa: E402
from render_profile import KIT  # noqa: E402

STATE = lambda: serve.log_dir() / 'multi-mode.json'


def gpu_mem():
    """{index: used MiB} for every GPU."""
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=20).stdout
    return {int(i): int(m) for i, m in (l.split(',') for l in out.strip().splitlines() if l.strip())}


def load_mode(path, stage=None):
    m = json.loads(Path(path).read_text(encoding='utf-8'))
    if stage is not None:
        st = m.get('stages') or []
        if not 0 <= stage < len(st):
            raise SystemExit(f'--stage {stage}: this mode has {len(st)} stages')
        for inst in m['instances']:
            inst['override'] = list(inst.get('override', [])) + st[stage]['override']
        m['name'] += f'@{st[stage].get("context", stage)}'
        print(f'stage {stage}: {st[stage]}')
    for inst in m['instances']:
        inst['profile'] = inst['profile'].replace('${KIT}', KIT.as_posix())
        if not Path(inst['profile']).is_absolute():
            inst['profile'] = str((Path(path).parent / inst['profile']).resolve())
    return m


def gpus(inst):
    return [int(x) for x in str(inst['gpu']).split(',') if str(x).strip() != '']


def check(m):
    problems, used, ports = [], {}, set()
    for inst in m['instances']:
        for g in gpus(inst):
            if g in used:
                problems.append(f'GPU {g} assigned to both {used[g]} and {inst["id"]}')
            used[g] = inst['id']
        if inst['port'] in ports:
            problems.append(f'port {inst["port"]} used twice')
        ports.add(inst['port'])
        if not Path(inst['profile']).exists():
            problems.append(f'{inst["id"]}: profile not found: {inst["profile"]}')
    try:
        present = set(gpu_mem())
        for g in used:
            if g not in present:
                problems.append(f'GPU {g} does not exist (nvidia-smi shows {sorted(present)})')
    except Exception as e:
        problems.append(f'nvidia-smi failed: {e}')
    return problems


def ns(inst, a, dry=False):
    return argparse.Namespace(profile=inst['profile'], port=inst['port'], set=inst.get('set', []), override=inst.get('override', []),
                              gpu=str(inst['gpu']), layer_split=inst.get('layer_split'), model_id=inst.get('model_id'),
                              parallel=inst.get('parallel'), host=a.host, api_key_file=a.api_key_file,
                              timeout=inst.get('timeout', 900), replace=False, allow_unlocked=False, dry_run=dry)


def stop_instances(ports):
    for p in ports:
        serve.cmd_stop(argparse.Namespace(port=p))


def wait_released(baseline, gpu_list, timeout=120, slack=400):
    """True once each GPU's used memory is back within `slack` MiB of its idle baseline."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        now = gpu_mem()
        busy = {g: now.get(g, 0) for g in gpu_list if now.get(g, 0) > baseline.get(str(g), baseline.get(g, 0)) + slack}
        if not busy:
            print(f'GPU memory released: {", ".join(f"GPU{g} {now[g]} MiB" for g in gpu_list)}')
            return True
        time.sleep(3)
    print(f'NOT RELEASED after {timeout}s: {busy} (baseline {baseline})')
    return False


def start_mode(m, a):
    started = []
    for inst in m['instances']:
        print(f'\n=== {m["name"]} / {inst["id"]}: GPU {inst["gpu"]}, port {inst["port"]}, model {inst.get("model_id")}')
        try:
            serve.cmd_start(ns(inst, a))
            started.append(inst['port'])
        except SystemExit as e:
            print(f'FAILED to start {inst["id"]}: {e}')
            return started, False
    return started, True


def save_state(mode_path, m, ports, baseline):
    STATE().write_text(json.dumps(dict(mode=str(mode_path), name=m['name'], ports=ports, baseline=baseline, switching=False,
                                       gpus=sorted({g for i in m['instances'] for g in gpus(i)}),
                                       since=time.strftime('%Y-%m-%d %H:%M:%S')), indent=1), encoding='utf-8')


def read_state():
    try:
        return json.loads(STATE().read_text(encoding='utf-8'))
    except Exception:
        return None


def cmd_up(a, switching=False):
    m = load_mode(a.mode, a.stage)
    probs = check(m)
    if probs and not a.dry_run:
        raise SystemExit('mode file problems:\n  ' + '\n  '.join(probs))
    if probs:
        print('WARNING (dry run) mode file problems:\n  ' + '\n  '.join(probs))
    st = read_state()
    if a.dry_run:
        for inst in m['instances']:
            serve.cmd_start(ns(inst, a, dry=True))
        return
    if st and st.get('ports') and not switching:
        raise SystemExit(f'mode "{st["name"]}" is running (ports {st["ports"]}). Use `switch` (transactional) or `down` first.')
    baseline = (st or {}).get('baseline') or {str(k): v for k, v in gpu_mem().items()}
    ports, ok = start_mode(m, a)
    if not ok:
        print('\nrolling back this mode: stopping what started')
        stop_instances(ports)
        wait_released(baseline, sorted({g for i in m['instances'] for g in gpus(i)}))
        if STATE().exists() and not switching: STATE().unlink()
        return False
    save_state(a.mode, m, ports, baseline)
    print(f'\nMODE {m["name"]} UP: ' + ', '.join(f'{i.get("model_id")} -> http://127.0.0.1:{i["port"]}/v1 (GPU {i["gpu"]})' for i in m['instances']))
    return True


def cmd_down(a):
    st = read_state()
    if not st:
        print('no mode recorded as running'); return True
    stop_instances(st['ports'])
    ok = wait_released(st['baseline'], st['gpus'])
    STATE().write_text(json.dumps({**st, 'ports': [], 'stopped': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1), encoding='utf-8')
    return ok


def cmd_switch(a):
    st = read_state()
    previous = st['mode'] if st and st.get('ports') else None
    if st:
        STATE().write_text(json.dumps({**st, 'switching': True}, indent=1), encoding='utf-8')
    if previous:
        print(f'stopping current mode {st["name"]} ...')
        if not cmd_down(a):
            raise SystemExit('previous mode did not release GPU memory: NOT starting the new mode. Investigate (troubleshooting.md).')
    if cmd_up(a, switching=True):
        return
    if previous:
        print(f'\nnew mode failed: restoring {previous}')
        if cmd_up(argparse.Namespace(**{**vars(a), 'mode': previous, 'stage': None}), switching=True):
            print('previous mode restored')
        else:
            print('RESTORE FAILED: no mode is running. Start one by hand after checking logs.')
    raise SystemExit(4)


def cmd_supervise(a):
    """Foreground supervisor for systemd / Task Scheduler. A `switch` run elsewhere marks the state as switching; the
    supervisor then adopts whatever mode the state file names afterwards."""
    import signal
    st = read_state()
    if not (st and st.get('ports') and Path(st['mode']).resolve() == Path(a.mode).resolve()):
        if st and st.get('ports'):
            if not cmd_down(a):
                raise SystemExit('could not release the previous mode')
        if not cmd_up(a, switching=True):
            raise SystemExit(3)
    stopping = {'v': False}
    def stop(*_):
        stopping['v'] = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    if hasattr(signal, 'SIGBREAK'):
        signal.signal(signal.SIGBREAK, stop)
    tries = {}
    while not stopping['v']:
        time.sleep(10)
        st = read_state() or {}
        if st.get('switching') or not st.get('ports'):
            continue
        m = load_mode(st['mode'])
        for inst in m['instances']:
            info = serve.read_pid(serve.pidfile(inst['port']))
            if info and serve.alive(int(info['pid'])):
                continue
            n = tries.get(inst['id'], 0)
            if n >= 3:
                continue
            tries[inst['id']] = n + 1
            print(f'{time.strftime("%H:%M:%S")} instance {inst["id"]} is down: restart {n + 1}/3 after {20 * (n + 1)} s', flush=True)
            time.sleep(20 * (n + 1))
            if not wait_released(st['baseline'], gpus(inst), timeout=60):
                print('its GPU memory is not released: not restarting'); continue
            try:
                serve.cmd_start(ns(inst, a))
            except SystemExit as e:
                print(f'restart failed: {e}')
    print('stopping the mode (service stop)')
    cmd_down(a)


def cmd_status(a):
    st = read_state()
    print('mode:', (st or {}).get('name'), '| file:', (st or {}).get('mode'), '| since:', (st or {}).get('since'))
    for p in (st or {}).get('ports', []):
        serve.cmd_status(argparse.Namespace(port=p, api_key_file=a.api_key_file))
    try:
        print('GPU memory (MiB):', gpu_mem(), '| idle baseline:', (st or {}).get('baseline'))
    except Exception as e:
        print('nvidia-smi failed:', e)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for n in ('up', 'switch', 'check', 'supervise'):
        s = sub.add_parser(n); s.add_argument('mode')
        s.add_argument('--host', default='127.0.0.1'); s.add_argument('--api-key-file'); s.add_argument('--dry-run', action='store_true')
        s.add_argument('--stage', type=int, help='apply stage N of the mode file (e.g. long-context 0=256K, 1=512K, 2=1M)')
    for n in ('down', 'status'):
        s = sub.add_parser(n); s.add_argument('--api-key-file')
    a = ap.parse_args()
    if a.cmd == 'check':
        probs = check(load_mode(a.mode)); print('\n'.join(probs) or 'mode file OK'); sys.exit(1 if probs else 0)
    ok = {'up': cmd_up, 'switch': cmd_switch, 'down': cmd_down, 'status': cmd_status, 'supervise': cmd_supervise}[a.cmd](a)
    sys.exit(0 if ok in (None, True) else 1)
