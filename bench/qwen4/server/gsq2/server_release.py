#!/usr/bin/env python3
"""Write bench/qwen4/results/release/coding-controlled-server.json (rendered by bench/qwen4/publication.py) from this
campaign's results/summary.json (gsq2_summary.py) and results/swe-server.json (swe_report.py).

  python server_release.py --finding "..."
"""
import argparse, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ap = argparse.ArgumentParser(); ap.add_argument('--finding', required=True); a = ap.parse_args()
S = json.loads((HERE / 'results/summary.json').read_text())
SWE = json.loads((HERE / 'results/swe-server.json').read_text())
P, L, C, K = S['perf'], S['loads'], S['correctness'], S['runtime_kld']
ENERGY = {'srv-iq4xs-id': L['S-iq4-id']['energy_wh'], 'srv-gsq3xxs-id': L['S-xxs-id']['energy_wh']}
MODELS = [  # name, model card, identical-settings label, optimized label, KV probe label, runtime KLD (16 chunks), SWE label
    ('Stock IQ4_XS', 'server-256k', 'P2-iq4-id', 'O-iq4-prod', 'P1-iq4-kvres0-int8', 0.0566, None, 'srv-iq4xs-id'),
    ('IQ4_XS + selective BF16', 'server-selective-bf16', 'P2-sel-id', 'O-sel-d3', None, 0.0531, None, None),
    ('GSQ-RCO IQ3_XXS', 'server-gsq-iq3xxs', 'P2-xxs-id', 'O-xxs-d3-kv0', 'P1-xxs-kvres0-int8', 0.1186, None, 'srv-gsq3xxs-id'),
    ('GSQ-RCO IQ3_S', 'server-gsq-iq3s', 'P2-iq3s-id', 'O-iq3s-d3-kv0', 'P1-iq3s-kvres0-int8', K['rt-K-iq3s']['mean_kld'], K['rt-K-iq3s']['same_top'], None),
]
D = ('4K', '29K', '106K', '213K')


def dec(lab): return ' / '.join(f"{P[lab][b]['decode']:.0f}" if b in P.get(lab, {}) else '—' for b in D)


runs = []
for name, card, idl, opt, probe, kld, top1, swe in MODELS:
    ld = L[idl]; c = C[idl]; q = c['qeval']
    s = dict(kld=f'{kld:.4f}' + (f' ({100 * top1:.1f} % top-1)' if top1 else ''),
             vram=f"{ld['peak_vram_mib']:,} MiB / {ld['expert_slots']:,} slots", ram=f"{ld['peak_engine_rss_gib']:.1f} GiB",
             dec_id=dec(idl), pf=f"{P[idl]['29K']['prefill']:,.0f} / {P[idl]['106K']['ttft']:.0f} s", tps=f"{P[idl]['29K']['tokens_per_step']:.2f}",
             jtok=f"{P[idl]['29K']['energy_j_per_token']:.2f}", dec_opt=dec(opt),
             kv=(f"{L[probe]['peak_vram_mib']:,} MiB, {L[probe]['expert_slots']:,} slots, {L[probe]['peak_engine_rss_gib']:.1f} GiB RAM" if probe else '—'),
             gate=f"{c['fence']} fences, {c['multi']} parallel, {c['stream']} stream, tools {q.get('tool_pass')}/{q.get('tool_total')}, parser failures {c['parser_failures']}")
    if swe:
        w = SWE[swe]['summary']
        s.update(swe=w['strict'], swe_min=f"{w['total_minutes']:.1f}", swe_h=f"{w['strict_per_hour']:.1f}",
                 swe_tok=f"{w['generated_tokens']:,} ({w['reasoning_tokens']:,})", swe_dec=f"{w['decode_tok_s']:.1f}",
                 swe_calls=f"{w['tool_calls']} / {w['invalid_tool_calls']}", swe_ref=w['shell_refusals'], swe_cache=f"{w['prompt_cache_pct']:.1f}",
                 swe_wh=f"{ENERGY[swe] / w['strict_passes']:.1f}")
    else:
        s.update(swe='not run', swe_min='—', swe_h='—', swe_tok='—', swe_dec='—', swe_calls='—', swe_ref='—', swe_cache='—', swe_wh='—')
    tasks = [f"{'Pass' if t['strict_passed'] else 'Fail'} · {t['agent_seconds']:.0f} s" for t in SWE[swe]['tasks']] if swe else ['—'] * 6
    runs.append(dict(name=name, model_id=card, summary=s, tasks=tasks))
METRICS = [('kld', 'Runtime KLD vs Q8_K_XL reference (16 chunks)'), ('vram', 'VRAM / GPU expert slots (identical settings)'),
           ('ram', 'Peak engine RAM (identical settings)'), ('dec_id', 'Decode tok/s, identical settings, 4.3K / 29K / 106K / 213K'),
           ('pf', 'Prefill tok/s at 29K / TTFT at 106K'), ('tps', 'Tokens per verify step at 29K'), ('jtok', 'GPU energy J/token at 29K'),
           ('dec_opt', 'Decode tok/s, optimized config, 4.3K / 29K / 106K / 213K'), ('kv', 'Whole 256K int8 KV in VRAM (probe)'),
           ('gate', 'Correctness and tool-call gate'), ('swe', 'SWE-bench strict passes'), ('swe_min', 'SWE-bench total minutes'),
           ('swe_h', 'Strict passes per hour'), ('swe_tok', 'Generated tokens (reasoning)'), ('swe_dec', 'Agent decode tok/s'),
           ('swe_calls', 'Tool calls / invalid'), ('swe_ref', 'Shell refusals'), ('swe_cache', 'Prompt tokens from prefix cache %'),
           ('swe_wh', 'GPU energy per strict pass (Wh)')]
out = dict(
    title='Controlled server comparison: GSQ-RCO on the RTX 2080 Ti (2026-12-09)',
    intro=('Server RTX 2080 Ti 22 GB at a 175 W cap, Ryzen 5 2600, 32 GB DDR4. Every run: Strata 0.1.77 (engine and serving layer), the official '
           '2026-12-07 MTP pack, IQ4_NL Engram locked in RAM, 262,144 allocated tokens, STRATA_BF16_TC=1. **Identical settings:** MTP depth 2, '
           'prompt lookup off, INT8 KV with 20,480 GPU-resident cells per attention layer (the rest streamed from pinned RAM), 4,096-token prefill '
           'chunks, 512 MiB VRAM reserve. **Optimized:** MTP depth 3 with the engine\'s default prompt lookup; GSQ variants also keep the whole KV in '
           'VRAM (IQ4_XS = the production configuration). SWE-bench used the identical settings, the same DSH harness, frozen images, prompts, '
           'budgets and strict grader as every coding row above, served through the gateway guard and an SSH tunnel. One run per configuration; '
           'IQ3_S and selective BF16 were not run on SWE-bench (IQ3_S judged too slow; selective BF16 slowest at long context with no memory advantage). '
           'The 2026-12-04 server row above (6/6, 58.1 min) used the ac85058 engine and production settings and is historical context only.'),
    metrics=[[k, n] for k, n in METRICS], tasks=[t['task'] for t in SWE['srv-iq4xs-id']['tasks']], runs=runs, finding=a.finding)
DA = HERE / 'results/draftab.json'   # drafting A/B on the production IQ4_XS config (phase.sh draftab, draftab_report.py)
if DA.exists():
    A = json.loads(DA.read_text())['configs']
    out['extra_tables'] = [dict(
        caption=('**Drafting A/B, production IQ4_XS (2026-12-09).** The unchanged production qwen4-256k configuration (no STRATA_BF16_TC, '
                 'unlike the identical-settings runs above); only the MTP drafting depth and prompt lookup vary. Two passes in opposite order; '
                 'medians of both. Agent replay: 6 OpenCode-like turns (~3K-token tool results, 15.3K final prompt), median per-turn decode. '
                 'Every run: 12/12 valid agent tool calls, tool test 16/16 acceptable, no swap, 175 W.'),
        headers=['Configuration', 'Decode 4.3K / 29K / 106K / 213K', 'Draft acceptance 4.3K / 29K / 106K / 213K', 'Agent replay tok/s (pass 1 / 2)',
                 'Agent acceptance', 'J/token at 106K'],
        rows=[[o['description'], ' / '.join(f"{o['depth'][b]['decode']:.1f}" for b in D),
               ' / '.join(f"{o['depth'][b]['accept']:.2f}" for b in D),
               f"{o['agent']['decode_median_by_pass']['p1']:.1f} / {o['agent']['decode_median_by_pass']['p2']:.1f}",
               f"{o['agent']['accept']:.2f}", f"{o['depth']['106K']['j_per_token']:.2f}"] for o in A.values()])]
p = ROOT / 'bench/qwen4/results/release/coding-controlled-server.json'
p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
print('wrote', p)
for r in runs: print(r['name'], r['summary'])
