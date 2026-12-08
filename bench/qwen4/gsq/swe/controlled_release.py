#!/usr/bin/env python3
"""Write bench/qwen4/results/release/coding-controlled.json (rendered by bench/qwen4/publication.py) from swe_report.py's
JSON for the two controlled desktop runs (same engine, drafter, Engram, KV, context, prompt-lookup setting and harness).

  python controlled_release.py --report docs/results/gsq-swe-20261208.json --finding "..."
"""
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUNS = [('qwen4-q4kxl-0177-desktop', 'Q4_K_XL', 'desktop-q4-q8', 0.04099),     # stored-weight KLD with the Q8_0 Engram (quality.json q4kxl-e8)
        ('qwen4-gsq3xxs-desktop', 'GSQ-RCO IQ3_XXS', 'desktop-gsq-iq3xxs', 0.11803)]
METRICS = [('kld', 'Mean KLD vs Q8_K_XL reference (stored weights)'), ('strict', 'Strict passes'), ('total_minutes', 'Total minutes'),
           ('mean_median', 'Mean / median task seconds'), ('strict_per_hour', 'Strict passes per hour'),
           ('generated', 'Generated tokens (reasoning)'), ('tokens_per_strict_pass', 'Generated tokens per strict pass'),
           ('decode_tok_s', 'Agent decode tok/s (generation time only)'), ('prefill_tok_s', 'Agent prefill tok/s (uncached input)'),
           ('prompt_cache_pct', 'Prompt tokens served from prefix cache %'), ('calls', 'Tool calls / invalid (reliability)'),
           ('shell_refusals', 'Shell refusals'), ('timeouts', 'Timeouts'), ('tests', 'Runs changing existing test lines'),
           ('memory', 'Peak VRAM MiB / engine RAM GiB / Windows commit GiB / min available GiB')]

ap = argparse.ArgumentParser(); ap.add_argument('--report', required=True); ap.add_argument('--finding', required=True)
a = ap.parse_args()
R = json.loads(Path(a.report).read_text(encoding='utf-8'))
tasks = [t['task'] for t in R[RUNS[0][0]]['tasks']]
runs = []
for label, name, model_id, kld in RUNS:
    s, ts = R[label]['summary'], R[label]['tasks']
    assert [t['task'] for t in ts] == tasks
    runs.append(dict(label=label, name=name, model_id=model_id, summary=dict(
        kld=f'{kld:.4f}', strict=s['strict'], total_minutes=f'{s["total_minutes"]:.1f}', mean_median=f'{s["mean_task_s"]:.0f} / {s["median_task_s"]:.0f}',
        strict_per_hour=f'{s["strict_per_hour"]:.1f}', generated=f'{s["generated_tokens"]:,} ({s["reasoning_tokens"]:,})',
        tokens_per_strict_pass=f'{s["tokens_per_strict_pass"]:,}' if s['tokens_per_strict_pass'] else '—',
        decode_tok_s=f'{s["decode_tok_s"]:.1f}', prefill_tok_s=f'{s["prefill_tok_s"]:,.0f}', prompt_cache_pct=f'{s["prompt_cache_pct"]:.1f}',
        calls=f'{s["tool_calls"]} / {s["invalid_tool_calls"]} ({100 * s["tool_reliability"]:.1f} %)', shell_refusals=s['shell_refusals'],
        timeouts=s['timeouts'], tests=s['runs_with_existing_test_removals'],
        memory=f'{s["peak_vram_mib"]:,} / {s["peak_engine_ws_gib"]:.1f} / {s["peak_commit_gib"]:.1f} / {s["min_avail_ram_gib"]:.1f}'),
        tasks=[f'{"Pass" if t["strict_passed"] else ("Grader pass, not strict" if t["grader_passed"] else "Fail")} · {t["agent_seconds"]:.0f} s' for t in ts]))
out = dict(
    title='Controlled desktop coding comparison (2026-12-08)',
    intro=('Both runs used the same RTX 5070 Ti desktop, Strata 0.1.77 native Windows (engine and serving layer), the official 2026-12-07 MTP '
           'iq4_nl pack at depth 2, the Q8_0 Engram read directly from the SSD, INT8 KV, 262,144 allocated tokens, a 1,024 MiB VRAM reserve '
           'and prompt lookup disabled. Only the weight trunk differs. The DSH harness, prompt, tools, sampling, 32,768-token budget, '
           '40-minute limit, frozen Docker images and strict grader are the ones used by every run in the table above; the first '
           'tool-bearing request of each task is byte-identical in size across all desktop runs. These two rows are the controlled '
           'comparison. The table above mixes engines, drafters, Engram placements and prompt-lookup settings and is historical context only. '
           'One run per configuration on six tasks cannot establish general superiority.'),
    metrics=[[k, n] for k, n in METRICS], tasks=tasks, runs=runs, finding=a.finding)
p = ROOT / 'bench/qwen4/results/release/coding-controlled.json'
p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
print('wrote', p)
