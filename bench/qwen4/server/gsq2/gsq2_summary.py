#!/usr/bin/env python3
"""Summarize the 2026-12-09 server GSQ-RCO investigation from its raw results (copied from ~/llm/q4lab/gsq2/results and logs):
q4bench.jsonl (per request: decode / prefill / TTFT / drafts / VRAM / engine RSS / power / PCIe / SSD), correct.jsonl,
runtime_kld.jsonl, the run logs (load lines, PEAK energy) and swe-server.json (swe_report.py).

  python gsq2_summary.py results/ > results/summary.txt   (also writes results/summary.json)
"""
import json, re, statistics as st, sys
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / 'results')
BANDS = (('4K', 3500, 5000), ('29K', 29000, 33000), ('106K', 100000, 110000), ('213K', 200000, 220000))


def rows(name):
    p = R / name
    return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()] if p.exists() else []


perf = {}
for d in rows('q4bench.jsonl'):
    if d.get('kind') != 'depth': continue
    b = next((n for n, lo, hi in BANDS if lo <= d['prompt_tokens'] <= hi), None)
    if not b: continue
    t = d.get('engine_timings') or {}
    perf.setdefault(d['label'], {}).setdefault(b, []).append(dict(
        decode=d['decode_tok_s'], prefill=d['prefill_tok_s'], ttft=d['ttft_s'], acc=t.get('draft_n_accepted') or 0, dn=t.get('draft_n') or 0,
        ct=d['completion_tokens'], vram=d.get('vram_peak_mib'), rss=d.get('rss_peak_gib'), ram=d.get('sys_ram_used_peak_gib'),
        power=d.get('power_mean_w'), pcie_rx=d.get('pcie_rx_mean_mbs'), pcie_tx=d.get('pcie_tx_mean_mbs'), ssd=d.get('disk_read_mib'),
        tokens=d['prompt_tokens'], needles=d.get('needles_ok')))
S = {}
for lab, bands in perf.items():
    S[lab] = {}
    for b, xs in bands.items():
        acc, dn, ct = sum(x['acc'] for x in xs), sum(x['dn'] for x in xs), sum(x['ct'] for x in xs)
        med = lambda k: round(st.median(x[k] for x in xs if x[k] is not None), 2) if any(x[k] is not None for x in xs) else None
        dec = [x['decode'] for x in xs]
        S[lab][b] = dict(n=len(xs), tokens=xs[0]['tokens'], decode=round(st.median(dec), 1), decode_range=[min(dec), max(dec)],
                         prefill=med('prefill'), ttft=med('ttft'), accept=round(acc / dn, 3) if dn else None,
                         tokens_per_step=round(ct / (ct - acc), 2) if dn and ct > acc else None, vram_mib=med('vram'), engine_rss_gib=med('rss'),
                         sys_ram_gib=med('ram'), power_w=med('power'), pcie_rx_mbs=med('pcie_rx'), pcie_tx_mbs=med('pcie_tx'), ssd_mib=med('ssd'),
                         energy_j_per_token=round(st.median(x['power'] / x['decode'] for x in xs if x['power']), 3),
                         needles=all(x['needles'] for x in xs))
loads = {}
for f in sorted(R.glob('logs/*.out')):
    t = f.read_text(encoding='utf-8', errors='replace')
    m = re.search(r'ready=1 after (\d+)s .*?vram=(\d+) MiB rss=([\d.]+)G', t)
    slots = re.search(r'expert cache (\d+) slots, ([\d.]+) GiB', t)
    kv = re.search(r'KV streaming: (\d+) of (\d+) cells', t)
    comp = re.search(r'complement ready: resident ([\d.]+) GiB', t)
    peak = re.search(r'PEAK [^:]+: VRAM (\d+) MiB, power (\d+) W, min MemAvailable (\d+) MiB, engine RSS ([\d.]+) GiB, energy ([\d.]+) Wh', t)
    sysl = re.search(r'swap in/out pages (\d+) (\d+) -> (\d+) (\d+) ; sda read/write sectors (\d+) (\d+) -> (\d+) (\d+)', t)
    loads[f.stem] = dict(load_s=int(m.group(1)) if m else None, vram_loaded_mib=int(m.group(2)) if m else None,
                         expert_slots=int(slots.group(1)) if slots else None, expert_vram_gib=float(slots.group(2)) if slots else None,
                         gpu_kv_cells=int(kv.group(1)) if kv else (262144 if 'kvres0' in f.stem or 'kv0' in f.stem else None),
                         pinned_expert_complement_gib=float(comp.group(1)) if comp else 0.0,
                         peak_vram_mib=int(peak.group(1)) if peak else None, min_mem_available_mib=int(peak.group(3)) if peak else None,
                         peak_engine_rss_gib=float(peak.group(4)) if peak else None, energy_wh=float(peak.group(5)) if peak else None,
                         swap_in_mib=round((int(sysl.group(3)) - int(sysl.group(1))) * 4 / 1024, 1) if sysl else None,
                         swap_out_mib=round((int(sysl.group(4)) - int(sysl.group(2))) * 4 / 1024, 1) if sysl else None,
                         ssd_read_gib=round((int(sysl.group(7)) - int(sysl.group(5))) * 512 / 2**30, 2) if sysl else None,
                         ssd_write_gib=round((int(sysl.group(8)) - int(sysl.group(6))) * 512 / 2**30, 2) if sysl else None)
corr = {d['label']: dict(fence=d['fence_answers'], code=d['fence_code_pass'], multi=d['multi_ok'], result=d['result_ok'], stream=d['stream_identical'],
                         parser_failures=d['parser_failures'], gate=d['gate_pass'],
                         qeval=(d.get('qeval') or {})) for d in rows('correct.jsonl')}
kld = {d['label']: {k: d[k] for k in ('mean_kld', 'same_top', 'ppl_ratio', 'rows') if k in d} for d in rows('runtime_kld.jsonl')}
swe = json.loads((R / 'swe-server.json').read_text()) if (R / 'swe-server.json').exists() else {}
out = dict(perf=S, loads=loads, correctness=corr, runtime_kld=kld, swe={k: v['summary'] for k, v in swe.items()})
(R / 'summary.json').write_text(json.dumps(out, indent=1))
for lab in sorted(S):
    print(f'{lab:24s} ' + '  '.join(f"{b}: {S[lab][b]['decode']:6.1f} [{S[lab][b]['decode_range'][0]:.0f}-{S[lab][b]['decode_range'][1]:.0f}] pf {S[lab][b]['prefill']:.0f} ttft {S[lab][b]['ttft']} "
                                     f"tps {S[lab][b]['tokens_per_step']} vram {S[lab][b]['vram_mib']} rss {S[lab][b]['engine_rss_gib']} P {S[lab][b]['power_w']} pcie {S[lab][b]['pcie_rx_mbs']} J/tok {S[lab][b]['energy_j_per_token']}"
                                     for b, *_ in BANDS if b in S[lab]))
for k, v in loads.items(): print(k, v)
for k, v in corr.items(): print(k, {x: y for x, y in v.items() if x != 'qeval'}, 'tools', v['qeval'].get('tool_pass'), '/', v['qeval'].get('tool_total'))
for k, v in kld.items(): print(k, v)
