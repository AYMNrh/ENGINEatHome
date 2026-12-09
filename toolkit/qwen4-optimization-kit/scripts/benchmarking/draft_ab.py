#!/usr/bin/env python3
"""Speculative-decoding A/B: MTP depth 2 / 3 x prompt lookup off / on, two passes in opposite order (Windows and Linux).

For each configuration: start the profile with only --spec / --suffix-draft changed (serve.py), run q4bench (fresh prompts at
several depths + the 8-case tool test + a 6-turn agent replay), stop the server. Pass 2 runs the configurations in reverse
order so drift (thermals, background load) does not favour one of them. Then draft_ab_report.py applies the promotion rule.

  python draft_ab.py --profile profiles/server-iq4xs/profile.json --corpus <STRATA_SRC>/engine/src --out results/ab
         [--configs d3on d3off d2on d2off] [--depths 4096,4096,32768,32768,131072,262144] [--port 8097] [--dry-run]

Run a memory watchdog alongside (scripts/monitoring/watchdog.py) and keep everything else identical between runs.
`--spec N` is the verify window INCLUDING the anchor token: --spec 3 = MTP depth 2, --spec 4 = depth 3.
"""
import argparse, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVE = HERE.parent / 'launch' / 'serve.py'
CONFIGS = {'d2off': ['spec=3', 'suffix-draft=0'], 'd2on': ['spec=3', 'suffix-draft=3'],
           'd3off': ['spec=4', 'suffix-draft=0'], 'd3on': ['spec=4', 'suffix-draft=3']}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--profile', required=True); ap.add_argument('--corpus', required=True, help='a source tree q4bench builds prompts from')
ap.add_argument('--out', required=True, help='results folder (q4bench.jsonl + draftab.json land here)')
ap.add_argument('--configs', nargs='+', default=['d3on', 'd3off', 'd2on', 'd2off'], choices=sorted(CONFIGS))
ap.add_argument('--depths', default='4096,4096,32768,32768,131072,262144')
ap.add_argument('--port', type=int, default=8097); ap.add_argument('--passes', type=int, default=2)
ap.add_argument('--set', action='append', default=[], metavar='VAR=VALUE')
ap.add_argument('--dry-run', action='store_true')
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
plan = []
for p in range(1, a.passes + 1):
    order = a.configs if p % 2 else list(reversed(a.configs))
    plan += [(c, f'p{p}') for c in order]
print('plan:', ', '.join(f'A-{c}-{p}' for c, p in plan))
for cfg, p in plan:
    label = f'A-{cfg}-{p}'
    start = [sys.executable, str(SERVE), 'start', a.profile, '--port', str(a.port)] + \
            sum((['--override', o] for o in CONFIGS[cfg]), []) + sum((['--set', s] for s in a.set), [])
    bench = [sys.executable, str(HERE / 'q4bench.py'), '--url', f'http://127.0.0.1:{a.port}', '--label', label,
             '--out', str(out / 'q4bench.jsonl'), '--corpus', a.corpus, '--depths', a.depths,
             '--tools', '--agent', '--agent-turns', '6', '--agent-chunk', '3000', '--agent-gen', '4096']
    stop = [sys.executable, str(SERVE), 'stop', '--port', str(a.port)]
    print(f'\n=== {label}  {time.strftime("%H:%M:%S")}')
    if a.dry_run:
        for c in (start, bench, stop): print('  $', ' '.join(c))
        continue
    if subprocess.run(start).returncode != 0:
        print(f'{label}: server failed to start, skipped'); continue
    try:
        subprocess.run(bench)
    finally:
        subprocess.run(stop)
if not a.dry_run:
    subprocess.run([sys.executable, str(HERE / 'draft_ab_report.py'), str(out)])
