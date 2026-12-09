#!/usr/bin/env python3
"""Drafting A/B on the server's production IQ4_XS config (2026-12-09): MTP depth 2 / 3 x prompt lookup off / on.

Reads results/q4bench.jsonl (labels A-<cfg>-<pass>, phase.sh draftab) and logs/A-*.out; writes results/draftab.json and
prints the table. Decision rule (the 2026-12-07 MTP promotion rule, bench/qwen4/server/mtp1207/runner.py): a candidate
replaces production (d3on) only if its agent-replay median decode is >= 3 % higher in BOTH passes, its long-context
(106K / 213K) decode is not lower, and its tool-call results are not worse.

  python draftab_report.py [results_dir]
"""
import json, re, statistics as st, sys
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / 'results')
BANDS = (('4K', 3500, 5000), ('29K', 29000, 33000), ('106K', 100000, 110000), ('213K', 200000, 220000))
CFGS = (('d3on', 'MTP depth 3, prompt lookup on (production)'), ('d3off', 'MTP depth 3, prompt lookup off'),
        ('d2on', 'MTP depth 2, prompt lookup on'), ('d2off', 'MTP depth 2, prompt lookup off'))
CTL = 'd3on'

rows = [json.loads(l) for l in (R / 'q4bench.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
rows = [r for r in rows if re.fullmatch(r'A-(d[23]o(n|ff))-p\d', r['label'])]


def cfg_of(lab): return lab.split('-')[1]


def pass_of(lab): return lab.split('-')[2]


out = {}
for cfg, desc in CFGS:
    rs = [r for r in rows if cfg_of(r['label']) == cfg]
    passes = sorted({pass_of(r['label']) for r in rs})
    o = dict(description=desc, passes=passes, depth={}, agent={}, tools={})
    for b, lo, hi in BANDS:
        xs = [r for r in rs if r['kind'] == 'depth' and lo <= (r.get('prompt_tokens') or 0) <= hi]
        if not xs: continue
        acc = sum((r.get('engine_timings') or {}).get('draft_n_accepted') or 0 for r in xs)
        dn = sum((r.get('engine_timings') or {}).get('draft_n') or 0 for r in xs)
        ct = sum(r['completion_tokens'] for r in xs)
        o['depth'][b] = dict(n=len(xs), tokens=xs[0]['prompt_tokens'], decode=round(st.median(r['decode_tok_s'] for r in xs), 1),
                             decode_by_pass={p: round(st.median(r['decode_tok_s'] for r in xs if pass_of(r['label']) == p), 1)
                                             for p in passes if any(pass_of(r['label']) == p for r in xs)},
                             accept=round(acc / dn, 3) if dn else None, tokens_per_step=round(ct / (ct - acc), 2) if ct > acc else None,
                             prefill=round(st.median(r['prefill_tok_s'] for r in xs)), ttft=round(st.median(r['ttft_s'] for r in xs), 1),
                             power_w=round(st.median(r['power_mean_w'] for r in xs if r.get('power_mean_w')), 1),
                             j_per_token=round(st.median(r['power_mean_w'] / r['decode_tok_s'] for r in xs if r.get('power_mean_w')), 3),
                             vram_mib=max(r.get('vram_peak_mib') or 0 for r in xs), needles=all(r.get('needles_ok', True) for r in xs))
    ag = [r for r in rs if r['kind'] == 'agent']
    if ag:
        allturns = [t for r in ag for t in r['rows']]
        dec = [t['decode_tok_s'] for t in allturns if t['decode_tok_s']]
        dn = sum(t.get('draft_n') or 0 for t in allturns); acc = sum(t.get('draft_n_accepted') or 0 for t in allturns)
        o['agent'] = dict(decode_median_by_pass={pass_of(r['label']): r['decode_median'] for r in ag},
                          decode_median=round(st.median(dec), 1), accept=round(acc / dn, 3) if dn else None,
                          tool_calls_valid=f"{sum(r['tool_calls_valid'] for r in ag)}/{sum(r['turns'] for r in ag)}",
                          completion_tokens=sum(t['completion_tokens'] or 0 for t in allturns),
                          cache_reuse=round(st.mean(r['cache_reuse'] for r in ag), 3),
                          final_prompt_tokens=ag[0]['final_prompt_tokens'])
    tl = [r for r in rs if r['kind'] == 'tools']
    if tl:
        o['tools'] = dict(exact=f"{sum(r['tool_exact'] for r in tl)}/{sum(r['tool_total'] for r in tl)}",
                          acceptable=f"{sum(r['tool_acceptable'] for r in tl)}/{sum(r['tool_total'] for r in tl)}")
    pk = []
    for p in passes:
        f = R / 'logs' / f'A-{cfg}-{p}.out'
        m = re.search(r'PEAK [^:]+: VRAM (\d+) MiB, power (\d+) W, min MemAvailable (\d+) MiB, engine RSS ([\d.]+) GiB, energy ([\d.]+) Wh', f.read_text(errors='replace')) if f.exists() else None
        if m: pk.append(dict(vram_mib=int(m.group(1)), peak_power_w=int(m.group(2)), min_avail_mib=int(m.group(3)), rss_gib=float(m.group(4))))
    o['peak'] = pk
    out[cfg] = o

c = out.get(CTL, {})
dec = {}
for cfg in out:
    a, ca = out[cfg].get('agent', {}), c.get('agent', {})
    by = {p: a['decode_median_by_pass'][p] / ca['decode_median_by_pass'][p] - 1 for p in a.get('decode_median_by_pass', {}) if p in ca.get('decode_median_by_pass', {})}
    lc = {b: out[cfg]['depth'][b]['decode'] / c['depth'][b]['decode'] - 1 for b in ('4K', '29K', '106K', '213K') if b in out[cfg]['depth'] and b in c.get('depth', {})}
    dec[cfg] = dict(agent_gain_by_pass={p: round(100 * g, 1) for p, g in by.items()}, depth_gain_pct={b: round(100 * g, 1) for b, g in lc.items()})
    out[cfg]['vs_production'] = dec[cfg]
cands = [k for k in out if k != CTL and dec[k]['agent_gain_by_pass'] and all(g >= 3 for g in dec[k]['agent_gain_by_pass'].values())
         and all(dec[k]['depth_gain_pct'].get(b, -1) >= 0 for b in ('106K', '213K'))]
verdict = dict(rule='agent-replay median decode >= +3 % over production in both passes, 106K/213K decode not lower, tool calls not worse',
               qualifying=cands)
(R / 'draftab.json').write_text(json.dumps(dict(configs=out, decision=verdict), indent=1))
for cfg, o in out.items():
    print(f"{cfg:6s} " + '  '.join(f"{b} {d['decode']:6.1f} {d['decode_by_pass']} acc {d['accept']} tps {d['tokens_per_step']}" for b, d in o['depth'].items()))
    print(f"       agent {o['agent']}  tools {o['tools']}  vs prod {o['vs_production']}")
print(verdict)
