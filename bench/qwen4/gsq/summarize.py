#!/usr/bin/env python3
"""Collect the GSQ-RCO campaign's raw results (both machines) into one JSON for the ledger/leaderboard.

  python summarize.py --desk F:/q4lab/maxq/results --server <copy of ~/llm/q4lab/gsq/results> --out docs/results/gsq-rco-20261208.json
Per q4bench label: median / min / max decode and prefill at ~4.3K and ~29K, TTFT, needles, draft acceptance and tokens per
verify step (completion / (completion - accepted)); per correctness label: the gate summary; runtime KLD rows as recorded.
"""
import argparse, json, os, statistics as st

ap = argparse.ArgumentParser(); ap.add_argument('--desk'); ap.add_argument('--server'); ap.add_argument('--out', required=True)
ap.add_argument('--prefix', default='A77,A74,B77,C77')
a = ap.parse_args()
pre = tuple(a.prefix.split(','))


def rows(path):
    if not path or not os.path.exists(path): return []
    out = []
    for l in open(path, encoding='utf-8', errors='replace'):
        try: out.append(json.loads(l))
        except Exception: pass
    return out


def perf(path, machine):
    res = {}
    for d in rows(path):
        lab = d.get('label', '')
        if not lab.startswith(pre) or d.get('kind') != 'depth': continue
        b = '29k' if d['prompt_tokens'] > 20000 else '4k'
        t = d.get('engine_timings') or {}
        e = res.setdefault(lab, dict(machine=machine, label=lab)).setdefault(b, dict(decode=[], prefill=[], ttft=[], needles=[], acc=[], dn=[], ct=[]))
        e['decode'].append(d['decode_tok_s']); e['prefill'].append(d['prefill_tok_s']); e['ttft'].append(d['ttft_s']); e['needles'].append(d.get('needles_ok'))
        e['acc'].append(t.get('draft_n_accepted') or 0); e['dn'].append(t.get('draft_n') or 0); e['ct'].append(d['completion_tokens'])
        e['prompt_tokens'] = d['prompt_tokens']
    for lab, r in res.items():
        for b in ('4k', '29k'):
            if b not in r: continue
            e = r[b]
            acc, dn, ct = sum(e['acc']), sum(e['dn']), sum(e['ct'])
            r[b] = dict(n=len(e['decode']), prompt_tokens=e['prompt_tokens'],
                        decode_median=round(st.median(e['decode']), 1), decode_min=min(e['decode']), decode_max=max(e['decode']),
                        prefill_median=round(st.median(e['prefill']), 0), ttft_median=round(st.median(e['ttft']), 2),
                        needles=f"{sum(bool(x) for x in e['needles'])}/{len(e['needles'])}",
                        draft_accept=round(acc / dn, 3) if dn else None, tokens_per_step=round(ct / (ct - acc), 2) if dn else 1.0)
    return res


def correct(path, machine):
    out = {}
    for d in rows(path):
        lab = d.get('label', '')
        if not lab.startswith(pre): continue
        q = d.get('qeval') or {}
        out[lab] = dict(machine=machine, fence_answers=d['fence_answers'], fence_code_pass=d['fence_code_pass'], fence_empty_by_cause=d['fence_empty_by_cause'],
                        fence_reasoning_ended_with_fence=d.get('fence_reasoning_ended_with_fence'), multi_ok=d['multi_ok'], result_ok=d['result_ok'],
                        stream_identical=d['stream_identical'], stream_nondeterministic=d.get('stream_nondeterministic'),
                        stream_preamble_only=d.get('stream_preamble_only'), parser_failures=d['parser_failures'], gate_pass=d['gate_pass'],
                        qeval_if=f"{q.get('if_pass')}/{q.get('if_total')}", qeval_code=f"{q.get('code_pass')}/{q.get('code_total')}", qeval_tools=f"{q.get('tool_pass')}/{q.get('tool_total')}")
    return out


R = dict(perf={}, correctness={}, runtime_kld=[])
for base, m in ((a.desk, 'desktop'), (a.server, 'server')):
    if not base: continue
    R['perf'].update(perf(os.path.join(base, 'strata.jsonl' if m == 'desktop' else 'q4bench.jsonl'), m))
    R['correctness'].update(correct(os.path.join(base, 'correct.jsonl'), m))
    R['runtime_kld'] += [dict(machine=m, **{k: v for k, v in d.items() if k not in ('args', 'per_chunk')}) for d in rows(os.path.join(base, 'runtime_kld.jsonl'))]
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(R, open(a.out, 'w'), indent=1)
for lab, r in sorted(R['perf'].items()):
    f = lambda b: (f"{r[b]['decode_median']} [{r[b]['decode_min']}-{r[b]['decode_max']}] pf {r[b]['prefill_median']:.0f} ttft {r[b]['ttft_median']} "
                   f"acc {r[b]['draft_accept']} tps {r[b]['tokens_per_step']}") if b in r else '-'
    print(f"{r['machine']:7s} {lab:22s} 4k: {f('4k')}\n{'':31s}29k: {f('29k')}")
for lab, c in sorted(R['correctness'].items()):
    print(c['machine'], lab, c['fence_answers'], c['fence_code_pass'], c['fence_empty_by_cause'], c['multi_ok'], c['result_ok'], c['stream_identical'], c['qeval_if'], c['qeval_code'], c['qeval_tools'], c['gate_pass'])
for k in R['runtime_kld']: print(k['machine'], k['label'], k['mean_kld'], k['same_top'], k['ppl_ratio'], k['rows'])
