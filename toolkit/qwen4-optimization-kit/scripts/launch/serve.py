#!/usr/bin/env python3
"""Start, stop and inspect a Strata OpenAI-compatible server from a kit profile (Windows and Linux).

  python serve.py start profiles/desktop-gsq-fast/profile.json [--port 8097] [--set VAR=VALUE] [--override spec=4]
  python serve.py start PROFILE --gpu 1 --port 8098 --model-id qwen4-gsq-gpu1        one instance on GPU 1 only
  python serve.py start PROFILE --gpu 0,1 --layer-split auto --port 8099               one model split over GPUs 0 and 1
  python serve.py run   PROFILE ...       the same, but stays in the foreground (for systemd / Task Scheduler)
  python serve.py status [--port 8097]
  python serve.py stop   [--port 8097]
  python serve.py start ... --dry-run          render + check only, start nothing

GPU numbers are nvidia-smi's (the serving layer sets CUDA_DEVICE_ORDER=PCI_BUS_ID). Network access: --host 0.0.0.0 (or a
VPN address) requires --api-key-file; the key reaches the server through the environment (STRATA_API_KEY), never argv.

Safety rules this script enforces (each one is a lesson from the campaign):
  * One server per port, tracked by a PID file (logs/serve-<port>.pid). `stop` kills only that PID and its children,
    never "every strata process" and never by a command-line pattern.
  * `start` refuses an occupied port instead of killing whatever is there (pass --replace to stop OUR server on
    that port first; a foreign process is never touched).
  * Linux: a profile with `--ple-io ram` needs RLIMIT_MEMLOCK unlimited, otherwise the Engram is silently NOT locked
    and decode suffers page faults. The script refuses unless --allow-unlocked.
  * After start it checks /health and /v1/models so a benchmark cannot hit the wrong endpoint, and prints the
    engine version and VRAM in use.
  * GPU conflicts: `start` refuses a GPU that another server started by this script still holds (PID files record
    the GPUs), so two modes cannot load onto the same card by accident.
Logs: <LOG_DIR>/<display_name>.{json,server.log,engine.log}. Needs only the Python standard library.
"""
import argparse, json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_profile import render, check_paths, KIT  # noqa: E402

WIN = os.name == 'nt'


def log_dir():
    d = Path(os.environ.get('LOG_DIR', KIT / 'logs'))
    d.mkdir(parents=True, exist_ok=True)
    return d


def pidfile(port):
    return log_dir() / f'serve-{port}.pid'


def read_pid(pf):
    """PID file -> dict(pid, run, name, port, gpu). Accepts the older 'pid run name' text form."""
    try:
        t = Path(pf).read_text().strip()
    except OSError:
        return None
    if t.startswith('{'):
        return json.loads(t)
    p = t.split()
    return dict(pid=int(p[0]), run=p[1] if len(p) > 1 else '', name=p[2] if len(p) > 2 else '', gpu=None)


def gpus_of(cfg):
    g = cfg.get('gpu', 0)
    if isinstance(g, bool) or g is None:
        return []
    return [int(x) for x in (g if isinstance(g, list) else [g])]


def http_json(url, timeout=3, key=''):
    try:
        req = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + key} if key else {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def port_busy(port):
    import socket
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(('127.0.0.1', port)) == 0


def alive(pid):
    if WIN:
        out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def kill_tree(pid):
    """Stop exactly this process and its children: TERM first, then KILL after a grace period."""
    if WIN:
        subprocess.run(['taskkill', '/PID', str(pid), '/T'], capture_output=True)
        for _ in range(30):
            if not alive(pid): return True
            time.sleep(1)
        subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True)
    else:
        try:
            os.killpg(pid, signal.SIGTERM)       # started with start_new_session: the group = server + engine
        except OSError:
            pass
        for _ in range(30):
            if not alive(pid): break
            time.sleep(1)
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
    time.sleep(2)
    return not alive(pid)


def vram():
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return '?'


def memlock_ok():
    if WIN:
        return True
    import resource
    soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    return soft == resource.RLIM_INFINITY


def cmd_start(a, foreground=False):
    cfg = render(a.profile, a.set, a.override, a.port)
    port = int(cfg.get('port', 8097))
    if a.gpu is not None:
        g = [int(x) for x in str(a.gpu).split(',') if x.strip() != '']
        cfg['gpu'] = g[0] if len(g) == 1 else g
        cfg['gpus_asked'] = True
    if a.layer_split:
        if len(gpus_of(cfg)) < 2:
            raise SystemExit('--layer-split needs two or more GPUs (--gpu 0,1)')
        cfg['layer_split'] = a.layer_split
    elif len(gpus_of(cfg)) > 1 and 'layer_split' not in cfg:
        cfg['layer_split'] = 'auto'
    if a.model_id:
        cfg['model_name'] = a.model_id
        cfg['display_name'] = a.model_id
    if a.parallel:
        cfg['parallel'] = a.parallel
    host = a.host or '127.0.0.1'
    key = ','.join(l.strip() for l in Path(a.api_key_file).read_text().splitlines() if l.strip()) if a.api_key_file else ''   # several lines = several accepted keys
    if host not in ('127.0.0.1', 'localhost', '::1') and not key:
        raise SystemExit(f'--host {host} exposes the model beyond this PC: give --api-key-file (see guides/remote-access.md)')
    miss = check_paths(cfg)
    if miss and not a.dry_run:
        raise SystemExit('missing files:\n  ' + '\n  '.join(miss))
    if miss:
        print('WARNING (dry run) missing files:\n  ' + '\n  '.join(miss))
    if '--ple-io' in cfg['args'] and cfg['args'][cfg['args'].index('--ple-io') + 1] == 'ram' and not memlock_ok() \
            and not a.allow_unlocked:
        raise SystemExit('RLIMIT_MEMLOCK is not unlimited: the Engram would not be locked in RAM (silent page faults).\n'
                         'Run `ulimit -l unlimited` as root / via prlimit, set LimitMEMLOCK=infinity in a systemd unit,\n'
                         'or start with --allow-unlocked if you accept it.')
    name = cfg.get('display_name', 'qwen4')
    d = log_dir()
    cfg['log'] = str(d / f'{name}.engine.log')
    py = cfg.pop('python', None) or os.environ.get('STRATA_PYTHON') or sys.executable   # not a Strata config key
    cfg_path = d / f'{name}.json'
    cfg_path.write_text(json.dumps(cfg, indent=1) + '\n', encoding='utf-8')
    server = Path(cfg['cwd']) / 'serve' / 'server.py'
    cmd = [py, str(server), '--engine', 'strata', '--config', str(cfg_path), '--host', host, '--port', str(port),
           '--tokenizer', cfg['tokenizer']]
    print('engine :', cfg['exe'])
    print('gpu    :', cfg.get('gpu'), ('layer_split=' + str(cfg['layer_split'])) if cfg.get('layer_split') else '')
    print('args   :', ' '.join(cfg['args']))
    print('server :', ' '.join(cmd))
    if a.dry_run:
        print('dry run: nothing started; config written to', cfg_path)
        return
    pf = pidfile(port)
    mine = set(gpus_of(cfg))
    for other in log_dir().glob('serve-*.pid'):
        info = read_pid(other)
        if not info or other == pf or not alive(int(info['pid'])):
            continue
        clash = mine & set(info.get('gpu') or [])
        if clash:
            raise SystemExit(f'GPU {sorted(clash)} is held by our server on port {info.get("port")} (PID {info["pid"]}). '
                             f'Stop it first (serve.py stop --port {info.get("port")}) or use multi_serve.py to switch modes.')
    if port_busy(port):
        if a.replace and pf.exists():
            print(f'port {port} busy: stopping our previous server (PID {pf.read_text().split()[0]})')
            cmd_stop(argparse.Namespace(port=port))
        else:
            raise SystemExit(f'port {port} is in use. Stop that server first (serve.py stop --port {port}) or pick another port. '
                             'This script never kills a process it did not start.')
    env = dict(os.environ, PYTHONPATH=cfg['cwd'], PYTHONDONTWRITEBYTECODE='1', **(cfg.get('env') or {}))
    env.pop('STRATA_API_KEY', None)
    if key:
        env['STRATA_API_KEY'] = key            # the server reads it from the environment (never on the command line)
    env.pop('CUDA_VISIBLE_DEVICES', None)      # the serving layer sets it from "gpu"; an inherited value would hide cards
    if WIN and cfg.get('lib_dirs'):
        env['PATH'] = os.pathsep.join(cfg['lib_dirs'] + [env.get('PATH', '')])
    out = open(d / f'{name}.server.log', 'w')
    kw = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if WIN else dict(start_new_session=True)
    p = subprocess.Popen(cmd, cwd=cfg['cwd'], env=env, stdout=out, stderr=subprocess.STDOUT, **kw)
    run_id = time.strftime('%Y%m%dT%H%M%S')
    pf.write_text(json.dumps(dict(pid=p.pid, run=run_id, name=name, port=port, gpu=sorted(mine), host=host,
                                  layer_split=cfg.get('layer_split'), profile=str(a.profile))) + '\n')
    t0 = time.time()
    while time.time() - t0 < a.timeout:
        if p.poll() is not None:
            raise SystemExit(f'server exited with code {p.returncode}; see {d / (name + ".server.log")} and {cfg["log"]}')
        h = http_json(f'http://127.0.0.1:{port}/health')
        m = http_json(f'http://127.0.0.1:{port}/v1/models', key=key)
        if h and h.get('loaded') and m and m.get('data'):
            ver = ''
            try:
                ver = next((ln.strip() for ln in open(cfg['log'], errors='replace') if 'session is up' in ln), '')
            except OSError:
                pass
            print(f'READY after {time.time() - t0:.0f} s on http://127.0.0.1:{port}/v1  model={m["data"][0].get("id")}  '
                  f'pid={p.pid} run={run_id}  VRAM {vram()}')
            if ver: print('engine :', ver[-120:])
            split = ''
            try:
                split = ' | '.join(ln.strip()[-110:] for ln in open(cfg['log'], errors='replace')
                                   if 'layer split' in ln or 'expert cache' in ln)
            except OSError:
                pass
            if split: print('placement:', split)
            if foreground:
                return p, pf
            return
        time.sleep(3)
    print(f'not ready after {a.timeout} s; stopping it'); kill_tree(p.pid); pf.unlink(missing_ok=True)
    raise SystemExit(3)


def cmd_run(a):
    """Foreground: start, then wait for the server; TERM/INT (service stop) stops exactly this server's tree."""
    res = cmd_start(a, foreground=True)
    if not res:
        return
    p, pf = res
    def stop(*_):
        kill_tree(p.pid); pf.unlink(missing_ok=True); sys.exit(0)
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    if WIN and hasattr(signal, 'SIGBREAK'):
        signal.signal(signal.SIGBREAK, stop)
    rc = p.wait()
    pf.unlink(missing_ok=True)
    print(f'server exited with code {rc}')
    sys.exit(rc or 1)        # a service manager restarts on a non-zero exit


def cmd_stop(a):
    pf = pidfile(a.port)
    if not pf.exists():
        print(f'no PID file for port {a.port}: nothing of ours to stop'); return
    pid = int(read_pid(pf)['pid'])
    if not alive(pid):
        print(f'PID {pid} already gone'); pf.unlink(); return
    ok = kill_tree(pid)
    pf.unlink(missing_ok=True)
    print(f'stopped PID {pid} and its children: {"ok" if ok else "STILL ALIVE - check manually"}; VRAM now {vram()}')


def cmd_status(a):
    pf = pidfile(a.port)
    h = http_json(f'http://127.0.0.1:{a.port}/health')
    m = http_json(f'http://127.0.0.1:{a.port}/v1/models')
    key = ([l.strip() for l in Path(a.api_key_file).read_text().splitlines() if l.strip()] or [''])[0] if getattr(a, 'api_key_file', None) else ''
    m = m or http_json(f'http://127.0.0.1:{a.port}/v1/models', key=key)
    print(f'port {a.port}: pidfile={read_pid(pf) if pf.exists() else "-"} health={h} '
          f'model={(m or {}).get("data", [{}])[0].get("id") if m else None} VRAM {vram()}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for n in ('start', 'run'):
        s = sub.add_parser(n); s.add_argument('profile'); s.add_argument('--port', type=int)
        s.add_argument('--set', action='append', default=[], metavar='VAR=VALUE')
        s.add_argument('--override', action='append', default=[], metavar='FLAG=VALUE', help='e.g. spec=4 or suffix-draft=0')
        s.add_argument('--gpu', help='GPU number(s) as nvidia-smi shows them: "1", or "0,1" for a layer split')
        s.add_argument('--layer-split', help='"auto" (default with two GPUs) or the first layer of each later GPU, e.g. "20"')
        s.add_argument('--model-id', help='model id the endpoint reports and accepts (e.g. qwen4-gsq-gpu0)')
        s.add_argument('--parallel', type=int, help='engine batch slots (concurrent conversations on ONE loaded model)')
        s.add_argument('--host', help='listen address (default 127.0.0.1); anything else needs --api-key-file')
        s.add_argument('--api-key-file', help='file holding the API key the server will require')
        s.add_argument('--timeout', type=int, default=900, help='seconds to wait for readiness')
        s.add_argument('--replace', action='store_true', help='stop OUR server already on this port first')
        s.add_argument('--allow-unlocked', action='store_true')
        s.add_argument('--dry-run', action='store_true')
    for n in ('stop', 'status'):
        x = sub.add_parser(n); x.add_argument('--port', type=int, default=8097)
        x.add_argument('--api-key-file')
    a = ap.parse_args()
    {'start': cmd_start, 'run': cmd_run, 'stop': cmd_stop, 'status': cmd_status}[a.cmd](a)
