#!/usr/bin/env python3
"""Verify which GPUs actually do the work - never trust an installer or a config file (Strata issue #8011).

  python dual_gpu_verify.py --endpoint gpu0=http://127.0.0.1:8097 --endpoint gpu1=http://127.0.0.1:8098   (independent)
  python dual_gpu_verify.py --endpoint split=http://127.0.0.1:8099 --expect-split                         (layer split)
  [--api-key-file KEY] [--log-dir LOG_DIR]

For each endpoint, alone: sample every GPU's utilization and memory (nvidia-smi, 0.2 s) while a ~400-token answer is
generated, and report which GPUs were busy. Then (independent mode) both endpoints at once: both GPUs must be busy at
the same time and each answer must be its own. With --expect-split one request must light up BOTH GPUs.
Also prints the engine's own placement lines from the logs (layer split ranges, expert-cache slots per CUDA device).
"""
import argparse, json, re, subprocess, threading, time, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--endpoint', action='append', required=True, metavar='NAME=URL')
ap.add_argument('--api-key-file'); ap.add_argument('--expect-split', action='store_true')
ap.add_argument('--log-dir', help='LOG_DIR of serve.py (default <kit>/logs)')
ap.add_argument('--busy-pct', type=int, default=30, help='utilization that counts as busy')
a = ap.parse_args()
KEY = (([l.strip() for l in open(a.api_key_file).read().splitlines() if l.strip()] or [''])[0]) if a.api_key_file else ''


def sample():
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=10).stdout
    return {int(i): (int(u), int(m)) for i, u, m in (l.split(',') for l in out.strip().splitlines())}


def ask(url, tag, res):
    body = dict(messages=[{'role': 'user', 'content': f'Write about 300 words about the history of {tag}. Start with the word {tag}.'}],
                max_tokens=400, temperature=0, reasoning_effort='off', model='x')
    h = {'Content-Type': 'application/json', **({'Authorization': 'Bearer ' + KEY} if KEY else {})}
    m = json.loads(urllib.request.urlopen(urllib.request.Request(url + '/v1/models', headers=h), timeout=30).read())
    body['model'] = m['data'][0]['id']
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), h), timeout=900).read())
    res[tag] = dict(text=d['choices'][0]['message'].get('content') or '', s=time.time() - t0, tokens=d['usage']['completion_tokens'])


def run(eps):
    res, peaks, stop = {}, {}, threading.Event()
    def sampler():
        while not stop.is_set():
            for g, (u, mem) in sample().items():
                pu, pm = peaks.get(g, (0, 0)); peaks[g] = (max(pu, u), max(pm, mem))
            time.sleep(0.2)
    s = threading.Thread(target=sampler); s.start()
    th = [threading.Thread(target=ask, args=(url, name.upper(), res)) for name, url in eps]
    for t in th: t.start()
    for t in th: t.join()
    stop.set(); s.join()
    busy = sorted(g for g, (u, _) in peaks.items() if u >= a.busy_pct)
    return res, peaks, busy


eps = [e.split('=', 1) for e in a.endpoint]
print('idle:', sample())
ok = True
for name, url in eps:
    res, peaks, busy = run([(name, url)])
    r = res[name.upper()]
    print(f'{name}: busy GPUs {busy}  peaks {peaks}  {r["tokens"]} tokens in {r["s"]:.1f} s ({r["tokens"] / r["s"]:.0f} tok/s incl. prefill)')
    if a.expect_split and len(busy) < 2:
        print('  FAIL: a layer split should keep both GPUs busy during one request'); ok = False
if len(eps) > 1:
    res, peaks, busy = run(eps)
    own = all(r['text'].strip().upper().startswith(t) for t, r in res.items())
    tot = sum(r['tokens'] for r in res.values()) / max(r['s'] for r in res.values())
    print(f'together: busy GPUs {busy}; each answer its own: {own}; aggregate {tot:.0f} tok/s; ' +
          ', '.join(f'{t} {r["tokens"] / r["s"]:.0f} tok/s' for t, r in res.items()))
    if len(busy) < 2 or not own:
        ok = False
ld = Path(a.log_dir) if a.log_dir else Path(__file__).resolve().parents[2] / 'logs'
for f in sorted(ld.glob('*.engine.log')):
    lines = [l.strip()[-150:] for l in open(f, errors='replace') if re.search(r'layer split|expert cache \d+ slots|CUDA\d|card order', l)]
    if lines:
        print(f'{f.name}:', *lines[-6:], sep='\n  ')
print('VERIFIED' if ok else 'NOT VERIFIED: see above')
raise SystemExit(0 if ok else 1)
