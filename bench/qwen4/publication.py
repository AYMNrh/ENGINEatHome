"""Generate and validate the Qwen4 campaign dataset, model cards, charts and leaderboard."""

import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path
from statistics import median

from bench.qwen4.catalog import BASALT, CODING, LLAMA_NEW, MODELS, RUNS

ROOT = Path(__file__).resolve().parents[2]
RAW = Path('bench/qwen4/results')
RELEASE = RAW / 'release'
DATASET = Path('docs/results/qwen4-campaign.json')
DEPTH = ('prompt_tokens', 'target_depth', 'completion_tokens', 'cached_tokens', 'ttft_s', 'prefill_tok_s',
         'decode_tok_s', 'needles_ok', 'finish', 'vram_peak_mib', 'rss_peak_gib', 'sys_ram_used_peak_gib',
         'disk_read_mib', 'major_faults', 'power_peak_w', 'power_mean_w', 'power_limit_w')


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8-sig'))


def read_jsonl(path):
    return [(line_no, json.loads(line)) for line_no, line in enumerate((ROOT / path).read_text(encoding='utf-8-sig').splitlines(), 1)
            if line.strip()]


def evidence(source, locator):
    return dict(path=source.as_posix(), locator=locator)


def from_run(label, date, kind, source, pointer, metrics, *, valid=True, anomaly=None):
    settings = RUNS[label]
    return dict(kind=kind, run=label, date=date, valid=valid, anomaly=anomaly,
                source=evidence(source, pointer), metrics=metrics, **settings)


def inference_records():
    paths = [RAW / name for name in ('strata.jsonl', 'strata-desk-native.jsonl', 'strata-desk.jsonl', 'baselines.jsonl')]
    paths += [RELEASE / name for name in ('strata-server-mixed.jsonl', 'strata-server-engine-ab.jsonl', 'strata-desktop.jsonl', 'basalt-desktop.jsonl', 'strata-desktop-0177.jsonl')]
    paths += [Path('bench/qwen4/server/gsq2/results/q4bench.jsonl')]   # 2026-12-09 server drafting A/B and qwen4-1m migration
    for path in paths:
        counts = defaultdict(int)
        for line, row in read_jsonl(path):
            label, kind = row['label'], row['kind']
            counts[label] += 1
            if label == 'S6-iq4xs-ple4nl-kvres-256k':
                label += '-cold' if counts[label] <= 6 else '-repeat'
            if label not in RUNS or kind not in ('depth', 'tools', 'agent'):
                continue
            valid, anomaly = True, None
            if label == 'base-inkling-obliterated' and counts[label] <= 5:
                valid, anomaly = False, 'First capture was served by the preceding model; replaced by the second run.'
            if kind == 'depth':
                metrics = {k: row.get(k) for k in DEPTH}
                if not (metrics['prompt_tokens'] and metrics['prefill_tok_s'] is not None and metrics['decode_tok_s'] is not None):
                    valid, anomaly = False, 'Incomplete request or unverified prompt depth.'
                if label.startswith(('Q6r-', 'Q6r2-')) and valid:
                    anomaly = 'Measured point within a partial SSD-fallback suite.'
            elif kind == 'tools':
                metrics = {k: row.get(k) for k in ('tool_exact', 'tool_acceptable', 'tool_total')}
            else:
                metrics = {k: row.get(k) for k in ('turns', 'tool_calls_valid', 'final_prompt_tokens', 'decode_median')}
                if not metrics['decode_median']:
                    speeds = [t['decode_tok_s'] for t in row.get('rows', []) if t.get('decode_tok_s')]
                    metrics['decode_median'] = median(speeds) if speeds else None
                metrics['eligible_for_headline'] = (valid and bool(metrics['turns']) and
                                                     metrics['tool_calls_valid'] == metrics['turns'])
                if valid and not metrics['eligible_for_headline']:
                    anomaly = 'Replay median excluded from headline ranking because one or more requested tool calls were invalid or missing.'
            metrics.update({k: row[k] for k in ('vram_peak_mib', 'rss_peak_gib', 'sys_ram_used_peak_gib', 'disk_read_mib') if k in row})
            yield from_run(label, row['time'][:10], kind, path, line, metrics, valid=valid, anomaly=anomaly)


def historical_records():
    legacy = Path('docs/results/qwen4-strata-20261204.json')
    yield from_run('llamabench-server', '2026-12-04', 'depth', legacy, 'server_baselines_same_harness.llamacpp_qwen4.d0',
                   dict(prompt_tokens=0, decode_tok_s=75.9, completion_tokens=128))
    yield from_run('llamabench-server', '2026-12-04', 'depth', legacy, 'server_baselines_same_harness.llamacpp_qwen4.d32k',
                   dict(prompt_tokens=32768, decode_tok_s=71.9, completion_tokens=128))
    for tokens, prefill, decode in ((0, 2710.53, 62.08), (32768, 2700.01, 59.69), (65536, 2623.84, 58.11)):
        yield from_run('llamabench-desktop', '2026-12-04', 'depth', RAW / 'llamacpp_desk_q4kxl.md', f'd{tokens}',
                       dict(prompt_tokens=tokens, completion_tokens=128, prefill_tok_s=prefill, decode_tok_s=decode))
    yield from_run('llamabench-q8-reference', '2026-12-05', 'depth', RELEASE / 'historical-notes.md', 'Q8 reference',
                   dict(prompt_tokens=0, completion_tokens=128, prefill_tok_s=333.38, decode_tok_s=31.92))
    for label, rows in (
        ('inkling-balanced-qualification', [(127671, 766.7, 35.8, 167.9, 20570), (185099, 652.5, 30.5, 285.7, 20572)]),
        ('inkling-maximum-qualification', [(126908, 583.7, 36.3, 220.3, 19852), (242134, 437.3, 26.8, 556.1, 19846)]),
    ):
        for tokens, prefill, decode, cold_prefill, vram in rows:
            yield from_run(label, '2026-11-22', 'depth', Path('docs/inkling-turing-20261122.md'), str(tokens),
                           dict(prompt_tokens=tokens, prefill_tok_s=prefill, decode_tok_s=decode,
                                cold_prefill_s=cold_prefill, needles_ok=None, retrieval='3/3 follow-ups; 7/7 hidden tests', vram_peak_mib=vram))
    gsq_path = Path('research/inkling-gsq-2080ti-20261129/gsq-deep.jsonl')
    for line, row in read_jsonl(gsq_path):
        metrics = {k: row[k] for k in ('prompt_tokens', 'ttft_s', 'prefill_tok_s', 'decode_cached_tok_s', 'cached_ttft_s')}
        yield from_run(row['label'], '2026-11-29', 'depth', gsq_path, line,
                       {**metrics, 'decode_tok_s': row['decode_cold_tok_s']})


def records():
    yield from inference_records()
    yield from historical_records()
    quality_path = RELEASE / 'quality.json'
    raw_quality = read_json(quality_path)
    for model_id, model in MODELS.items():
        key = model['quality']
        if key:
            engine, commit = BASALT if key == 'basalt-nvfp4' else LLAMA_NEW
            yield dict(kind='quality', model_id=model_id, run=key, date='2026-12-05', valid=True, engine=engine,
                       commit=commit, source=evidence(quality_path, key), metrics=raw_quality[key],
                       engram='SSD Q8_0' if key == 'basalt-nvfp4' else ('Q8_0' if key.endswith('-e8') else 'IQ4_NL'),
                       workload='64×512 token probability-distribution comparison')
    yield dict(kind='quality-reference', model_id='q8kxl', run='q8kxl-reference', date='2026-12-05', valid=True,
               engine=LLAMA_NEW[0], commit=LLAMA_NEW[1], source=evidence(quality_path, 'reference_ppl'),
               metrics={'perplexity': raw_quality['q80-e8']['reference_ppl']}, engram='Q8_0',
               workload='64×512 token reference logits')
    for line, row in read_jsonl(RELEASE / 'coding.jsonl'):
        label = row['label']
        model_id, (engine, commit), kv, mtp, engram = CODING[label]
        date, context = row.pop('date'), row.pop('context_capacity')
        row.pop('label')
        row.pop('model_id')
        yield dict(kind='coding', model_id=model_id, run=label, date=date, valid=True, engine=engine, commit=commit,
                   context_capacity=context, kv=kv, mtp=mtp, engram=engram, workload='Frozen 6-task SWE-bench subset',
                   source=evidence(RELEASE / 'coding.jsonl', line), metrics=row)
    quick = {'E3a': 'desktop-q4-q8', 'E3b': 'desktop-q6kxl', 'E4a': 'desktop-q4kxl', 'E4b': 'desktop-q6kxl',
             'E6a': 'desktop-mixq6', 'E7a': 'basalt-dflash2', 'E7b': 'basalt-mtp'}
    for line, row in read_jsonl(RELEASE / 'quick-eval.jsonl'):
        prefix = row['label'].split('-')[0]
        run_label = next(label for label, meta in RUNS.items() if label.startswith(prefix + '-') or prefix in ('E4a', 'E4b') and
                         label.startswith('E1b-' if prefix == 'E4a' else 'E3b-'))
        selected = RUNS[run_label]
        yield dict(kind='short-eval', run=row['label'], date=row['time'][:10], valid=True,
                   source=evidence(RELEASE / 'quick-eval.jsonl', line), metrics={k: v for k, v in row.items() if k not in ('label', 'time')},
                   **{**selected, 'model_id': quick[prefix], 'workload': 'Short instruction, code and tool-call checks'})


def consolidated():
    result = []
    for row in records():
        model = MODELS[row['model_id']]
        result.append({'hardware': model['hardware'], 'quantization': model['quantization'], 'notes': None,
                       'anomaly': None, 'context_capacity': None, 'kv': None, 'mtp': None, **row})
    return dict(schema_version=1, models=MODELS, records=result)


def show(value, digits=None):
    if value is None:
        return '—'
    if digits is not None:
        return f'{value:,.{digits}f}'
    if isinstance(value, int):
        return f'{value:,}'
    return str(value)


def mb(value):
    return show(value / 1024 if value is not None else None, 2)


def link(row, base):
    source = row['source']
    location = f'#L{source["locator"]}' if isinstance(source['locator'], int) else ''
    return f'[{row["run"]}]({base}{source["path"]}{location})'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |',
                      *('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)]) + '\n'


def card(slug, model, rows):
    def terms(row):
        return f'{row["engine"]} · `{show(row["commit"])}` · {show(row["context_capacity"])} ctx · {show(row["kv"])} KV · {show(row["mtp"])} MTP · {row["engram"]}'

    parts = [f'# {model["name"]}\n\n**{model["status"]}.** {model["notes"]}',
             f'- **Architecture** {model["architecture"]}\n- **Hardware** {model["hardware"]}\n- **Quantization** {model["quantization"]}\n- **Routed experts** {model["experts"]}\n- **Dense weights** {model["dense"]}',
             '## Checkpoints\n\n' + table(['Upstream / revision', 'File', 'SHA256'], [
                 (f'[{x["repository"]}](https://huggingface.co/{x["repository"]}) · `{x["revision"] or "unavailable"}`',
                  f'[`{x["file"]}`](https://huggingface.co/{x["repository"]}/blob/{x["revision"] or "main"}/{x["file"]})', f'`{x["sha256"]}`')
                 for x in model['checkpoints']]),
             f'## Reproduction\n\n[Commands and benchmark conditions](../{model["recipe"]}) · [Methodology](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json). A dash indicates an unavailable measurement.']
    configs = read_json(Path('bench/qwen4/recipes/strata-runs.json'))
    captured = dict.fromkeys(r['run'] for r in rows if r['run'] in configs and r['valid'])
    if captured:
        parts += ['Render one of the recorded configurations. Pass your Linux `llm` directory or your Windows benchmark directory to `--root`.\n\n'
                  '```sh\n' + '\n'.join(f'python -m bench.qwen4.recipes.prepare_strata {name} --root "$LAB_ROOT" --output {name}.runtime.json'
                                      for name in captured) + '\n```']
    quality = [r for r in rows if r['kind'].startswith('quality')]
    if quality:
        parts += ['## Distribution fidelity\n\n' + table(['Reference comparison', 'Mean KLD ↓', 'Top-1 ↑', 'Perplexity'], [
            (link(r, '../../'), show(r['metrics'].get('kld'), 6), show(r['metrics'].get('top1_pct'), 3), show(r['metrics'].get('perplexity'), 6)) for r in quality])]
    depths = [r for r in rows if r['kind'] == 'depth']
    if slug == 'server-iq4xs':
        parts += ['The [current 256K profile](server-256k.md) and [1M profile](server-1m.md) have separate configuration and evidence cards.']
    if depths:
        sessions = defaultdict(list)
        for r in depths:
            sessions[r['run']].append(r)
        parts += ['## Inference\n\n' + table(['Capture', 'Engine · allocated context · KV · MTP · Engram', 'Startup s', 'GPU slots / 29K hit %', 'Peak RAM / Windows commit GiB', 'SSD R/W', 'Swap or page-outs'], [
            (link(r, '../../'), terms(r), show(r.get('startup_s')), f'{show(r.get("gpu_expert_slots"))} / {show(r.get("expert_hit_pct_29k"))}',
             f'{show(max((v["metrics"].get("sys_ram_used_peak_gib") or 0 for v in group), default=0) or None, 2)} / {show(r.get("windows_commit_gib"))}',
             f'{show(r["run_ssd_read_gib"], 2)} / {show(r["run_ssd_write_gib"], 2)} GiB run' if 'run_ssd_read_gib' in r else
             f'{show(r["request_ssd_read_mib"], 2)} / {show(r["request_ssd_write_mib"], 2)} MiB requests' if 'request_ssd_read_mib' in r else '—',
             f'{show(r["request_page_out_mib"])} MiB page-outs' if 'request_page_out_mib' in r else
             f'{show(r["request_swap_in_mib"])} / {show(r["request_swap_out_mib"])} MiB swap in/out' if 'request_swap_in_mib' in r else '—')
            for group in sessions.values() for r in group[:1]])]
        parts += [table(['Capture', 'Actual prompt', 'Prefill tok/s', 'Decode tok/s', 'TTFT s', 'Peak VRAM MiB', 'SSD read MiB', 'Retrieval / validity'], [
            (link(r, '../../'), show(m.get('prompt_tokens') if r['valid'] else None), show(m.get('prefill_tok_s'), 1) if r['valid'] else '—',
             show(m.get('decode_tok_s'), 2) if r['valid'] else '—', show(m.get('ttft_s', m.get('cold_prefill_s')), 3), show(m.get('vram_peak_mib')),
             show(m.get('disk_read_mib')), (m.get('retrieval') or ('Pass' if m.get('needles_ok') is True else 'Miss' if m.get('needles_ok') is False else '—'))
             if r['valid'] else r['anomaly']) for r in depths for m in [r['metrics']]])]
    tool_rows = [r for r in rows if r['kind'] in ('tools', 'agent', 'short-eval') and r['valid']]
    if tool_rows:
        parts += ['## Tool calls and replay\n\n' + table(['Capture', 'Check', 'Outcome'], [
            (link(r, '../../'), r['kind'], (f'{m["tool_exact"]}/{m["tool_total"]} exact, {m["tool_acceptable"]} acceptable' if r['kind'] == 'tools' else
             f'{show(m.get("decode_median"), 1)} tok/s median, {m["tool_calls_valid"]}/{m["turns"]} valid turns' +
             ('' if m['eligible_for_headline'] else ' (excluded from headline ranking)') if r['kind'] == 'agent' else
             f'Instruction {m.get("if_pass")}/{m.get("if_total")}; code {m.get("code_pass")}/{m.get("code_total")}; tools {show(m.get("tool_pass"))}/{show(m.get("tool_total"))}'))
            for r in tool_rows for m in [r['metrics']]])]
    coding = [r for r in rows if r['kind'] == 'coding']
    if coding:
        parts += ['## Frozen coding subset\n\n' + table(['Run', 'Engine', 'Strict passes', 'Minutes', 'Per-task evidence'],
                  [(label, group[0]['engine'], f'{sum(r["metrics"]["strict_passed"] for r in group)}/{len(group)}',
                    show(sum(r['metrics']['agent_seconds'] for r in group) / 60, 1), '[Leaderboard](../leaderboard.md#frozen-coding-subset)')
                   for label, group in group_by(coding, 'run').items()])]
    return '\n\n'.join(parts).rstrip() + '\n'


def group_by(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    return grouped


def agent_outcome(row):
    metrics = row['metrics']
    valid = f'{metrics["tool_calls_valid"]}/{metrics["turns"]}'
    return f'{show(metrics["decode_median"], 1)} ({valid})' if metrics['eligible_for_headline'] else f'Excluded ({valid})'


def fidelity_ranking(records):
    # The second Basalt drafter and the server profile aliases share their weight scores.
    rows = [r for r in records if r['kind'] == 'quality' and r['model_id'] not in ('basalt-dflash2', 'server-iq4xs')]
    top = sorted(rows, key=lambda row: -row['metrics']['top1_pct'])
    top_rank = {row['model_id']: rank for rank, row in enumerate(top, 1)}
    return [(rank, top_rank[row['model_id']], row)
            for rank, row in enumerate(sorted(rows, key=lambda row: row['metrics']['kld']), 1)]


def leaderboard(data):
    all_rows = data['records']
    models = data['models']
    title = '# Qwen4 campaign leaderboard\n\n[Model catalog](models/README.md) · [Reproduction and methodology](qwen4-reproduction.md) · [Mixed precision](mixed-precision.md) · [Machine-readable data](results/qwen4-campaign.json). A dash means unavailable.'
    parts = [title, '## Distribution fidelity\n\nKLD describes probability-distribution fidelity to the **quantized UD-Q8_K_XL + Q8_0 Engram reference**, with lower values closer. Top-1 agreement counts identical most-probable tokens. Neither metric ranks intelligence or agent performance: GSQ-RCO IQ3_XXS sits near the bottom of this table yet completed every task of the [controlled coding comparison](#controlled-desktop-coding-comparison-2026-12-08), so numerical fidelity and measured coding capability can diverge substantially. The reference perplexity is 5.932855. Basalt scored the same reference on its own decode path. The Q8_0 and Basalt figures below use raw precision (earlier rounded summaries gave 0.02850 and 0.06620).']
    parts += [table(['KLD rank', 'Top-1 rank', 'Weights', 'Mean KLD ↓', 'Top-1 ↑', 'PPL'], [
        (kld_rank, top_rank, f'[{models[r["model_id"]]["name"]}](models/{r["model_id"]}.md)',
         show(r['metrics']['kld'], 5), f'{show(r["metrics"]["top1_pct"], 2)}%', show(r['metrics']['perplexity'], 4))
        for kld_rank, top_rank, r in fidelity_ranking(all_rows)])]
    parts += ['## Inference by GPU and engine\n\nFigures are from fresh populated prompts unless the workload states otherwise. Each cell reports decode / prefill tok/s / TTFT seconds. Approximate bands use actual depths. Run IDs link to the raw capture; each row keeps its own MTP, KV, Engram and workload. The agent column shows medians only for replays that made valid tool calls on every requested turn.']
    sessions = group_by([r for r in all_rows if r['kind'] in ('depth', 'agent')], 'run')
    groups = defaultdict(list)
    for session in sessions.values():
        row = session[0]
        if any(r['kind'] == 'depth' and r['valid'] for r in session):
            groups[(row['hardware'].split(',')[0], row['engine'])].append(session)
    def band(tokens):
        if 3500 <= tokens <= 5000:
            return 0
        if 29000 <= tokens <= 33000:
            return 1
        if 100000 <= tokens <= 110000:
            return 2
        return None

    def summary(session):
        by_depth = ['—'] * 3
        other = []
        for r in session:
            if r['kind'] == 'depth' and r['valid']:
                m = r['metrics']
                cell = ' / '.join((show(m.get('decode_tok_s'), 1), show(m.get('prefill_tok_s'), 0), show(m.get('ttft_s'), 2)))
                tokens = m['prompt_tokens']
                b = band(tokens) if r['workload'] == 'q4bench' else None
                if b is not None:
                    by_depth[b] = cell
                else:
                    other.append(f'{show(tokens)}: {cell}')
        first = session[0]
        agent = next((agent_outcome(r) for r in session if r['kind'] == 'agent' and r['valid']), '—')
        flags = f'{show(first["context_capacity"])} · {show(first["kv"])} · {show(first["mtp"])} · {first["engram"]}'
        if first['workload'] != 'q4bench':
            flags += f' · {first["workload"]}'
        return (link(first, '../'), flags, *by_depth, '<br>'.join(other) or '—', show(first.get('startup_s')), agent)

    for (gpu, engine), sessions_for_engine in sorted(groups.items()):
        def rate_at_29k(session):
            return next((r['metrics']['decode_tok_s'] for r in session if r['kind'] == 'depth' and r['valid'] and
                         band(r['metrics']['prompt_tokens']) == 1), -1)
        parts += [f'### {gpu} · {engine}\n\n' + table(['Capture', 'Capacity · KV · MTP · Engram', '4K', '29–32K', '106K', 'Other populated depths', 'Ready s', 'Agent median'],
                  [summary(session) for session in sorted(sessions_for_engine, key=rate_at_29k, reverse=True)])]
    parts += ['## Long-context leaderboard\n\nRanked by completed populated prompt length. TTFT and the historical Inkling cold-prefill measurement are shown separately in the same column. Retrieval on the Qwen4 benchmark is a two-needle check. The Inkling rows use historical offline coding and follow-ups.']
    long_rows = sorted((r for r in all_rows if r['kind'] == 'depth' and r['valid'] and r['metrics']['prompt_tokens'] >= 180000),
                       key=lambda r: r['metrics']['prompt_tokens'], reverse=True)
    parts += [table(['Capture', 'Actual prompt', 'Capacity / KV / MTP', 'Prefill tok/s', 'TTFT or cold prefill s', 'Decode tok/s', 'Retrieval', 'Memory / placement'], [
        (link(r, '../'), show(m['prompt_tokens']), f'{show(r["context_capacity"])} / {r["kv"]} / {show(r["mtp"])}',
         show(m.get('prefill_tok_s'), 1), show(m.get('ttft_s', m.get('cold_prefill_s')), 2), show(m.get('decode_tok_s'), 2),
         m.get('retrieval') or ('Pass' if m.get('needles_ok') else '—'),
         f'{show(m.get("sys_ram_used_peak_gib"), 2)} GiB RAM · {r["engram"]}' + (f' · {r["notes"]}' if r['notes'] else ''))
        for r in long_rows for m in [r['metrics']]])]
    parts += ['## Frozen coding subset\n\nSix selected SWE-bench Verified tasks, one run per configuration and a 40-minute timeout per task. Strict requires held-out test success and an agent that finished within the limit. Time is summed agent wall time. The grader replaces protected tests. The test edit audit flags suspicious removals or replacements of existing test lines and separates additive changes. It does not infer intent. A one-task difference cannot establish general coding ability.']
    coding = group_by([r for r in all_rows if r['kind'] == 'coding'], 'run')
    ranking = []
    for label, rows in coding.items():
        m = [r['metrics'] for r in rows]
        summary_row = (f'[{label}](models/{rows[0]["model_id"]}.md)', rows[0]['engine'], f'{sum(x["strict_passed"] for x in m)}/{len(m)}',
                       show(sum(x['agent_seconds'] for x in m) / 60, 1),
                       f'{sum(x["tool_calls"] for x in m):,} / {sum(x["tool_errors"] for x in m):,}',
                       show(sum(x['completion_tokens'] for x in m)), sum(x['timed_out'] for x in m),
                       sum((x['test_edit_review'] or {}).get('existing_test_lines_removed_or_replaced', 0) > 0 for x in m))
        ranking.append((sum(x['strict_passed'] for x in m), sum(x['agent_seconds'] for x in m), summary_row))
    parts += [table(['Run', 'Engine', 'Strict', 'Minutes', 'Tools / errors', 'Generated tokens', 'Timeouts', 'Runs with existing test removals'],
                    [row for _, _, row in sorted(ranking, key=lambda x: (-x[0], x[1]))])]
    for name in ('coding-controlled.json', 'coding-controlled-server.json'):   # desktop (2026-12-08), server (2026-12-09)
        controlled_path = RELEASE / name
        if not (ROOT / controlled_path).is_file():
            continue
        ctl = read_json(controlled_path)
        runs = ctl['runs']
        parts += [f'## {ctl["title"]}\n\n{ctl["intro"]}']
        parts += [table(['Metric', *(f'[{r["name"]}](models/{r["model_id"]}.md)' for r in runs)],
                        [(name, *(r['summary'].get(key, '—') for r in runs)) for key, name in ctl['metrics']])]
        parts += [table(['Task', *(r['name'] for r in runs)],
                        [(task, *(r['tasks'][i] for r in runs)) for i, task in enumerate(ctl['tasks'])])]
        for extra in ctl.get('extra_tables', []):
            parts += [f'{extra["caption"]}\n\n' + table(extra['headers'], extra['rows'])]
        parts += [ctl['finding']]
    for label, rows in coding.items():
        parts += [f'### {label}\n\n' + table(['Task', 'Grader / strict', 'Seconds', 'Calls / errors', 'Tokens', 'Timeout', 'Existing test lines removed or replaced'], [
            (f'[{m["task"]}]({"../" + r["source"]["path"]}#L{r["source"]["locator"]})',
             f'{"Pass" if m["passed"] else "Fail"} / {"Pass" if m["strict_passed"] else "Fail"}', show(m['agent_seconds'], 1),
             f'{m["tool_calls"]} / {m["tool_errors"]}', show(m['completion_tokens']), 'Yes' if m['timed_out'] else 'No',
             show((m['test_edit_review'] or {}).get('existing_test_lines_removed_or_replaced'))) for r in rows for m in [r['metrics']]])]
    return '\n\n'.join(parts).rstrip() + '\n'


def chart(data):
    series = [('B0-prod-control', 'IQ4_XS control', '#2957aa'), ('B3-iq4xs-selective-bf16', 'Selective BF16', '#007a5c'),
              ('B4-iq4xs-all-bf16', 'Full BF16', '#9d4c11')]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="252" viewBox="0 0 720 252" role="img" aria-labelledby="title desc">',
           '<title id="title">Server decode on RTX 2080 Ti at 175 W</title>',
           '<desc id="desc">Compare 29.4K and 105.8K fresh prompt decode for three IQ4_XS configurations.</desc>',
           '<rect width="720" height="252" fill="#fff"/>', '<g font-family="sans-serif" fill="#182230">',
           '<text x="24" y="33" font-weight="bold" font-size="20">Server decode at 175 W</text>',
           '<text x="24" y="56" font-size="13">Tokens per second · 29.4K (top) and 105.8K (bottom)</text>']
    for index, (run, name, color) in enumerate(series):
        points = [r['metrics'] for r in data['records'] if r['run'] == run and r['kind'] == 'depth' and r['valid'] and r['metrics']['prompt_tokens'] >= 29000]
        y = 81 + index * 51
        svg.append(f'<text x="24" y="{y + 17}" font-size="15">{escape(name)}</text>')
        for offset, m in enumerate(points):
            row_y = y + offset * 16
            width = m['decode_tok_s'] * 3.6
            svg.extend([f'<rect x="165" y="{row_y}" width="{width:.1f}" height="11" fill="{color}" opacity="{1 if not offset else .62}"/>',
                        f'<text x="{173 + width:.1f}" y="{row_y + 10}" font-size="12">{m["decode_tok_s"]:.1f}</text>'])
    return '\n'.join([*svg, '</g></svg>', ''])


def generate(check):
    data = consolidated()
    models = data['models']
    by_model = group_by(data['records'], 'model_id')
    outputs = {DATASET: json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
               Path('docs/leaderboard.md'): leaderboard(data), Path('docs/assets/qwen4-decode.svg'): chart(data),
               Path('docs/models/README.md'): '# Model catalog\n\n[Leaderboard](../leaderboard.md) · [Reproduction](../qwen4-reproduction.md) · [Data](../results/qwen4-campaign.json)\n\n' +
               table(['Configuration', 'Status', 'Hardware'], [(f'[{m["name"]}]({slug}.md)', m['status'], m['hardware'].split(',')[0]) for slug, m in models.items()])}
    for slug, model in models.items():
        outputs[Path(f'docs/models/{slug}.md')] = card(slug, model, by_model.get(slug, []))
    differences = []
    for relative, content in outputs.items():
        path = ROOT / relative
        if check:
            if not path.is_file() or path.read_text(encoding='utf-8') != content:
                differences.append(relative.as_posix())
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding='utf-8', newline='\n')
    if differences:
        raise SystemExit('Regenerate these files: ' + ', '.join(differences))
    print(f'{len(outputs)} generated files, {len(models)} configurations, {len(data["records"])} benchmark records')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    generate(parser.parse_args().check)
