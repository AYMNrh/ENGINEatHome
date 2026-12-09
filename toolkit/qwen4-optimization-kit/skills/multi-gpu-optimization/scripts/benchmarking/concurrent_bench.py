#!/usr/bin/env python3
"""Solo vs simultaneous benchmark for several endpoints (independent instances, or a gateway pool).

  python concurrent_bench.py --endpoint gpu0=http://127.0.0.1:8097 --endpoint gpu1=http://127.0.0.1:8098 \
         --corpus <STRATA_SRC>/engine/src --out results/concurrent [--depths 4096,32768] [--api-key-file KEY] [--no-solo]

Phase 1 (solo): q4bench on each endpoint alone. Phase 2 (together): the same q4bench runs on every endpoint at the same
moment. While each phase runs it samples per-GPU memory and utilization, available RAM, Windows commit / Linux swap.
Report: per-endpoint decode / prefill / TTFT solo vs together, aggregate completion tokens per wall-clock second,
peak RAM pressure and swap. Rows are q4bench JSONL (labels <name>-solo, <name>-together) in <out>/q4bench.jsonl.
Needs scripts/benchmarking/q4bench.py from this kit (found automatically) and nvidia-smi. Do NOT report the aggregate as
"2x" unless phase 2 measured it; CPU, RAM bandwidth, PCIe and SSD are shared and usually cost something.
"""
import argparse, json, os, statistics as st, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve()
Q4 = next((p / 'scripts/benchmarking/q4bench.py' for p in HERE.parents if (p / 'scripts/benchmarking/q4bench.py').exists()), None)


def mem_now():
    out = {}
    try:
        if os.name == 'nt':
            import ctypes
            class MS(ctypes.Structure):
                _fields_ = [('l', ctypes.c_ulong), ('x', ctypes.c_ulong), ('tp', ctypes.c_ulonglong), ('ap', ctypes.c_ulonglong),
                            ('tpf', ctypes.c_ulonglong), ('apf', ctypes.c_ulonglong), ('a', ctypes.c_ulonglong), ('b', ctypes.c_ulonglong), ('c', ctypes.c_ulonglong)]
            m = MS(); m.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            out = dict(avail_gib=m.ap / 2 ** 30, commit_headroom_gib=m.apf / 2 ** 30)
        else:
            mi = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
            out = dict(avail_gib=mi['MemAvailable'] / 2 ** 20, swap_used_gib=(mi['SwapTotal'] - mi['SwapFree']) / 2 ** 20)
        g = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=10).stdout
        out['gpus'] = {int(i): (int(m), int(u)) for i, m, u in (l.split(',') for l in g.strip().splitlines())}
    except Exception:
        pass
    return out


def run_phase(eps, a, suffix, out):
    stop, peaks = threading.Event(), {'min_avail': 1e9, 'min_commit': 1e9, 'max_swap': 0, 'gpu_mem': {}, 'gpu_util': {}}
    def sampler():
        while not stop.is_set():
            m = mem_now()
            peaks['min_avail'] = min(peaks['min_avail'], m.get('avail_gib', 1e9))
            peaks['min_commit'] = min(peaks['min_commit'], m.get('commit_headroom_gib', 1e9))
            peaks['max_swap'] = max(peaks['max_swap'], m.get('swap_used_gib', 0))
            for g, (mem, u) in m.get('gpus', {}).items():
                peaks['gpu_mem'][g] = max(peaks['gpu_mem'].get(g, 0), mem); peaks['gpu_util'][g] = max(peaks['gpu_util'].get(g, 0), u)
            time.sleep(1)
    th = threading.Thread(target=sampler); th.start()
    procs, t0 = [], time.time()
    for name, url in eps:
        cmd = [sys.executable, str(Q4), '--url', url, '--label', f'{name}-{suffix}', '--out', str(out / 'q4bench.jsonl'),
               '--corpus', a.corpus, '--depths', a.depths, '--gen', str(a.gen)]
        if a.model: cmd += ['--model', a.model]
        env = dict(os.environ)
        if a.api_key_file: env['Q4BENCH_API_KEY'] = (([l.strip() for l in open(a.api_key_file).read().splitlines() if l.strip()] or [''])[0])
        procs.append(subprocess.Popen(cmd, env=env, stdout=open(out / f'{name}-{suffix}.log', 'w'), stderr=subprocess.STDOUT))
        if suffix == 'solo':
            procs[-1].wait()
    for p in procs: p.wait()
    wall = time.time() - t0
    stop.set(); th.join()
    return wall, peaks


def summarize(out, labels):
    rows = [json.loads(l) for l in open(out / 'q4bench.jsonl', encoding='utf-8') if l.strip()]
    res = {}
    for lab in labels:
        d = [r for r in rows if r.get('label') == lab and r.get('kind') == 'depth' and r.get('decode_tok_s')]
        if d:
            res[lab] = dict(decode=round(st.median(r['decode_tok_s'] for r in d), 1), prefill=round(st.median(r['prefill_tok_s'] for r in d)),
                            ttft=round(st.median(r['ttft_s'] for r in d), 2), tokens=sum(r['completion_tokens'] for r in d))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--endpoint', action='append', required=True, metavar='NAME=URL')
    ap.add_argument('--corpus', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--depths', default='4096,32768'); ap.add_argument('--gen', type=int, default=256)
    ap.add_argument('--model'); ap.add_argument('--api-key-file'); ap.add_argument('--no-solo', action='store_true')
    a = ap.parse_args()
    if not Q4: raise SystemExit('q4bench.py not found (run from inside the kit)')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    eps = [e.split('=', 1) for e in a.endpoint]
    report = {}
    if not a.no_solo:
        wall, peaks = run_phase(eps, a, 'solo', out)
        report['solo'] = dict(wall_s=round(wall, 1), peaks=peaks, rows=summarize(out, [f'{n}-solo' for n, _ in eps]))
    wall, peaks = run_phase(eps, a, 'together', out)
    rows = summarize(out, [f'{n}-together' for n, _ in eps])
    report['together'] = dict(wall_s=round(wall, 1), peaks=peaks, rows=rows,
                              aggregate_completion_tok_per_wall_s=round(sum(r['tokens'] for r in rows.values()) / wall, 1))
    (out / 'concurrent.json').write_text(json.dumps(report, indent=1))
    for ph, r in report.items():
        print(f'{ph}: wall {r["wall_s"]} s, min available RAM {r["peaks"]["min_avail"]:.1f} GiB, peak GPU mem {r["peaks"]["gpu_mem"]}')
        for lab, x in r['rows'].items():
            print(f'   {lab:20s} decode {x["decode"]} tok/s  prefill {x["prefill"]}  ttft {x["ttft"]} s')
    print('aggregate (together):', report['together']['aggregate_completion_tok_per_wall_s'], 'completion tok per wall-second (includes prefill time)')
    if report['together']['peaks'].get('max_swap', 0) > 0.5 or report['together']['peaks']['min_avail'] < 2:
        print('WARNING: memory pressure during the simultaneous phase: this configuration is not safe as is')


if __name__ == '__main__':
    main()
