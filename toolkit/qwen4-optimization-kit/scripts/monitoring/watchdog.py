#!/usr/bin/env python3
"""Memory watchdog for inference runs (Windows and Linux, standard library only).

Watches one or more targets (PIDs, or serve.py PID files: one per GPU instance) and stops exactly those process trees
when the machine is about to page, instead of letting the OS swap for an hour. Memory is system-wide, so with two
instances --stop newest (default) stops the most recently started one first; --stop all stops every watched target. Thresholds (all configurable):
  --min-avail-mib 2048          available physical memory (Linux MemAvailable / Windows available)
  --min-commit-headroom-mib 1536  Windows only: commit limit minus committed bytes (WDDM charges VRAM to commit)
  --max-swapout-mib 128 --window 60   Linux only: more than this swapped out within the window = sustained paging
  --max-swapout-total-mib 1024        Linux only: total swapped out since the watchdog started
Telemetry: one CSV row every --interval seconds (time, available, commit or swap, target RSS).

  python watchdog.py --pidfile logs/serve-8097.pid --log logs/watchdog.csv
  python watchdog.py --pidfile logs/serve-8097.pid --pidfile logs/serve-8098.pid --stop newest
  python watchdog.py --pid 12345 --observe-only        (log and warn, never kill)

Exit codes: 0 target ended normally, 3 target stopped by the watchdog.
"""
import argparse, collections, ctypes, json, os, signal, subprocess, sys, time
from pathlib import Path

WIN = os.name == 'nt'


def mem_linux():
    info = {}
    for line in open('/proc/meminfo'):
        k, v = line.split(':'); info[k] = int(v.split()[0]) // 1024
    vm = {}
    for line in open('/proc/vmstat'):
        k, v = line.split(); vm[k] = int(v)
    return dict(avail=info['MemAvailable'], swap_used=info['SwapTotal'] - info['SwapFree'], pswpout=vm.get('pswpout', 0))


def mem_windows():
    class MS(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong), ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
    m = MS(); m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    # ullTotalPageFile / ullAvailPageFile are the commit limit / commit available for the system
    return dict(avail=m.ullAvailPhys // 2**20, commit_headroom=m.ullAvailPageFile // 2**20, commit_limit=m.ullTotalPageFile // 2**20)


def alive(pid):
    if WIN:
        return str(pid) in subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True).stdout
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False


def rss_mib(pid):
    try:
        if WIN:
            out = subprocess.run(['powershell', '-NoProfile', '-Command',
                                  f'(Get-Process -Id {pid} -ErrorAction SilentlyContinue | % WorkingSet64)'], capture_output=True, text=True).stdout
            return int(out.strip() or 0) // 2**20
        return int(open(f'/proc/{pid}/status').read().split('VmRSS:')[1].split()[0]) // 1024
    except Exception:
        return 0


def stop_tree(pid):
    if WIN:
        subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True)
    else:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(pid), sig)
            except OSError:
                try: os.kill(pid, sig)
                except OSError: pass
            time.sleep(5)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--pid', type=int, action='append', default=[])
ap.add_argument('--pidfile', action='append', default=[])
ap.add_argument('--stop', choices=('newest', 'all'), default='newest')
ap.add_argument('--min-avail-mib', type=int, default=2048)
ap.add_argument('--min-commit-headroom-mib', type=int, default=1536)
ap.add_argument('--max-swapout-mib', type=int, default=128); ap.add_argument('--window', type=int, default=60)
ap.add_argument('--max-swapout-total-mib', type=int, default=1024)
ap.add_argument('--interval', type=int, default=2)
ap.add_argument('--log', help='CSV telemetry file')
ap.add_argument('--observe-only', action='store_true', help='never stop anything; only log and warn')
a = ap.parse_args()
def pid_of(pf):
    t = Path(pf).read_text().strip()
    return int(json.loads(t)['pid']) if t.startswith('{') else int(t.split()[0])


targets = list(a.pid) + [pid_of(p) for p in a.pidfile]          # in start order: PID files are given oldest first
targets = [p for p in targets if alive(p)]
if not targets:
    raise SystemExit('no running target (give --pid or --pidfile)')
pid = targets[-1]
log = open(a.log, 'a') if a.log else None
hist = collections.deque(maxlen=max(1, a.window // a.interval))
start = None
print(f'watching PIDs {targets} ({"observe only" if a.observe_only else "stops " + a.stop + " on memory pressure"})', flush=True)
while any(alive(p) for p in targets):
    targets = [p for p in targets if alive(p)]
    pid = targets[-1]
    m = mem_windows() if WIN else mem_linux()
    why = None
    if m['avail'] < a.min_avail_mib:
        why = f'available {m["avail"]} MiB < {a.min_avail_mib}'
    if WIN and m['commit_headroom'] < a.min_commit_headroom_mib:
        why = f'commit headroom {m["commit_headroom"]} MiB < {a.min_commit_headroom_mib}'
    if not WIN:
        start = m['pswpout'] if start is None else start
        hist.append(m['pswpout'])
        win_mib, tot_mib = (hist[-1] - hist[0]) * 4 // 1024, (m['pswpout'] - start) * 4 // 1024
        if win_mib > a.max_swapout_mib:
            why = f'{win_mib} MiB swapped out in {a.window} s (sustained paging)'
        elif tot_mib > a.max_swapout_total_mib:
            why = f'{tot_mib} MiB swapped out since start'
    row = f'{time.strftime("%H:%M:%S")},{m["avail"]},{m.get("commit_headroom", m.get("swap_used"))},' + ';'.join(str(rss_mib(p)) for p in targets)
    if log: log.write(row + '\n'); log.flush()
    if why:
        print(f'{time.strftime("%H:%M:%S")} MEMGUARD: {why}', flush=True)
        if not a.observe_only:
            for p in (targets if a.stop == 'all' else [pid]):
                stop_tree(p)
                print(f'stopped PID {p} and its children', flush=True)
            if a.stop == 'all' or len(targets) == 1:
                sys.exit(3)
            targets = [p for p in targets if p != pid]
            hist.clear(); start = None
            time.sleep(15)
    time.sleep(a.interval)
print('all targets ended', flush=True)
