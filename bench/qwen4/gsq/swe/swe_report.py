#!/usr/bin/env python3
"""Per-task and per-run metrics for the frozen 6-task SWE-bench subset (bench/qwen4/agent_eval.py runs), from the saved
run folders only: result.json (grader + strict), traffic.json (one row per model request: seconds, TTFT, usage incl.
cached and reasoning tokens), dsh.stdout.jsonl (agent events), agent.patch / heldout-tests.patch, and - for runs that
have it - the desktop memwatch.csv (5 s samples) for peak VRAM / RAM inside each task's window.

  python swe_report.py --root F:/q4lab/agent-eval --labels qwen4-gsq3xxs-desktop,qwen4-q4kxl-desktop,... \
      --memwatch qwen4-gsq3xxs-desktop=F:/q4lab/maxq/logs/memwatch.csv --out docs/results/gsq-swe-20261208.json

Derived fields (same definitions for every run):
  prefill tok/s  = sum(prompt - cached) / sum(TTFT)            over requests with usage
  decode tok/s   = sum(completion) / sum(request seconds - TTFT)
  tool time      = agent wall time - summed model request time (tool execution + agent/Docker overhead; requests are sequential)
  max context    = max(prompt + completion) of one request
  invalid tool calls = tool results with status 'error' + assistant text that contains raw tool-call markup the parser did
                       not turn into a call (<tool_call>, <function=)
  shell refusals = assistant text (not thinking) saying it cannot run / execute commands
  test edits     = maxq/tools/tamper_check.py's rule: lines removed from or replaced in an existing test file
"""
import argparse, json, re, statistics as st
from datetime import datetime
from pathlib import Path

TEST = re.compile(r'(^|/)(tests?|testing)(/|$)|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$')   # = tamper_check.py
REFUSAL = re.compile(r"\b(i\s+(can(?:'|no)t|cannot|am unable to|'m unable to|do not have|don't have)\s+(the ability to\s+|access to\s+)?"
                     r"(run|execute|access a shell|access the shell|use the bash|run shell|execute shell|run commands))", re.I)
RAW_CALL = re.compile(r'<tool_call>|<function=')


def test_edits(patch):
    """Lines removed/replaced in existing test files, new test files, changed existing test files (tamper_check.py rule)."""
    removed, added_files, changed_files = 0, 0, 0
    for part in re.split(r'^diff --git ', patch, flags=re.M)[1:]:
        m = re.search(r'^\+\+\+ b/(.+)$', part, re.M)
        if not m or not TEST.search(m.group(1)): continue
        if re.search(r'^--- /dev/null', part, re.M): added_files += 1; continue
        changed_files += 1
        removed += len([l for l in part.splitlines() if l.startswith('-') and not l.startswith('---') and l[1:].strip()])
    return dict(files_added=added_files, existing_files_changed=changed_files, existing_test_lines_removed_or_replaced=removed)


def memwatch(path):
    rows = []
    if not path or not Path(path).exists(): return rows
    for l in Path(path).read_text(encoding='ascii', errors='replace').splitlines()[1:]:
        f = l.split(',')
        try: rows.append((f[0], float(f[1]), float(f[2]), int(f[5] or 0), float(f[7] or 0)))
        except Exception: pass
    return rows


def task_metrics(d, mem):
    r = json.loads((d / 'result.json').read_text())
    traffic = json.loads((d / 'traffic.json').read_text()) if (d / 'traffic.json').exists() else []
    events = []
    for l in (d / 'dsh.stdout.jsonl').read_text(encoding='utf-8', errors='replace').splitlines():
        if l.startswith('{'):
            try: events.append(json.loads(l))
            except Exception: pass
    use = [t for t in traffic if t.get('usage')]
    pt = sum(t['usage'].get('prompt_tokens') or 0 for t in use)
    cached = sum(((t['usage'].get('prompt_tokens_details') or {}).get('cached_tokens') or 0) for t in use)
    ct = sum(t['usage'].get('completion_tokens') or 0 for t in use)
    rt = sum(((t['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens') or 0) for t in use)
    ttft = sum(t['ttft'] for t in use); gen_s = sum(max(t['seconds'] - t['ttft'], 1e-9) for t in use)
    texts = [e.get('text') or '' for e in events if e.get('type') == 'text']
    results = [e for e in events if e.get('type') == 'tool_result']
    errs = [i for i, e in enumerate(events) if e.get('type') == 'tool_result' and (e.get('status') == 'error' or e.get('error'))]
    recovered = sum(any(x.get('type') == 'tool_result' and x.get('status') == 'completed' for x in events[i + 1:]) for i in errs)
    patch = (d / 'agent.patch').read_text(encoding='utf-8', errors='replace') if (d / 'agent.patch').exists() else ''
    out = dict(task=r['task'], task_index=r['task_index'], run_dir=d.name, grader_passed=r['passed'], strict_passed=r['strict_passed'],
               agent_finished=r['agent_finished'], timed_out=r['timed_out'], finish_reason=(r.get('finish_reason') or {}).get('kind'),
               grade=r.get('grade'), agent_seconds=r['agent_seconds'], model_seconds=r.get('model_seconds'),
               tool_seconds=round(r['agent_seconds'] - (r.get('model_seconds') or 0), 1),
               requests=r['model_requests'], model_errors=r.get('model_errors'), usage_requests=len(use),
               prompt_tokens=pt, cached_tokens=cached, uncached_prompt_tokens=pt - cached, completion_tokens=ct, reasoning_tokens=rt,
               prefill_tok_s=round((pt - cached) / ttft, 1) if ttft else None, decode_tok_s=round(ct / gen_s, 1) if use else None,
               max_context_tokens=max(((t['usage'].get('prompt_tokens') or 0) + (t['usage'].get('completion_tokens') or 0) for t in use), default=None),
               tool_calls=r['tool_calls'], tool_results=len(results), tool_errors=len(errs), tool_errors_recovered=recovered,
               raw_tool_markup_in_text=sum(bool(RAW_CALL.search(t)) for t in texts),
               shell_refusals=sum(bool(REFUSAL.search(t)) for t in texts), tools_by_name=r.get('tools_by_name'),
               duplicate_calls=r.get('duplicate_calls'), patch_bytes=len(patch.encode()),
               patch_files=re.findall(r'^\+\+\+ b/(.+)$', patch, re.M), test_edit_review=test_edits(patch),
               first_tool_request_bytes=next((t['request_bytes'] for t in traffic if t['request_bytes'] > 10000), None))
    out['invalid_tool_calls'] = out['tool_errors'] + out['raw_tool_markup_in_text']
    st_ = json.loads((d / 'status.json').read_text()) if (d / 'status.json').exists() else {}
    if mem and st_.get('started'):
        a = datetime.fromtimestamp(st_['started']).strftime('%H:%M:%S')
        b = datetime.fromtimestamp(st_['started'] + r['agent_seconds'] + 60).strftime('%H:%M:%S')   # + grading
        w = [m for m in mem if a <= m[0] <= b and m[4] > 0]
        if w: out.update(peak_vram_mib=max(m[3] for m in w), min_avail_ram_gib=min(m[1] for m in w),
                         peak_commit_gib=max(m[2] for m in w), peak_engine_ws_gib=max(m[4] for m in w))
    return out


def summarize(tasks):
    s = [t for t in tasks if t['strict_passed']]; secs = [t['agent_seconds'] for t in tasks]
    calls = sum(t['tool_calls'] for t in tasks); inval = sum(t['invalid_tool_calls'] for t in tasks)
    gen = sum(t['completion_tokens'] for t in tasks); hours = sum(secs) / 3600
    u = [t for t in tasks if t['prefill_tok_s']]
    return dict(strict=f'{len(s)}/{len(tasks)}', strict_passes=len(s), grader_passes=sum(t['grader_passed'] for t in tasks),
                total_minutes=round(sum(secs) / 60, 1), mean_task_s=round(st.mean(secs), 1), median_task_s=round(st.median(secs), 1),
                generated_tokens=gen, reasoning_tokens=sum(t['reasoning_tokens'] for t in tasks),
                prompt_tokens=sum(t['prompt_tokens'] for t in tasks), cached_tokens=sum(t['cached_tokens'] for t in tasks),
                strict_per_hour=round(len(s) / hours, 2) if hours else None,
                tokens_per_strict_pass=round(gen / len(s)) if s else None,
                minutes_on_failed=round(sum(t['agent_seconds'] for t in tasks if not t['strict_passed']) / 60, 1),
                requests=sum(t['requests'] for t in tasks), tool_calls=calls, tool_errors=sum(t['tool_errors'] for t in tasks),
                invalid_tool_calls=inval, tool_reliability=round(1 - inval / calls, 4) if calls else None,
                shell_refusals=sum(t['shell_refusals'] for t in tasks), timeouts=sum(t['timed_out'] for t in tasks),
                tool_minutes=round(sum(t['tool_seconds'] for t in tasks) / 60, 1), model_minutes=round(sum(t['model_seconds'] or 0 for t in tasks) / 60, 1),
                decode_tok_s=round(gen / sum(t['completion_tokens'] / t['decode_tok_s'] for t in u), 1) if u else None,
                prefill_tok_s=round(sum(t['uncached_prompt_tokens'] for t in u) / sum(t['uncached_prompt_tokens'] / t['prefill_tok_s'] for t in u if t['prefill_tok_s']), 1) if u else None,
                max_context_tokens=max((t['max_context_tokens'] or 0) for t in tasks),
                runs_with_existing_test_removals=sum(t['test_edit_review']['existing_test_lines_removed_or_replaced'] > 0 for t in tasks),
                peak_vram_mib=max((t.get('peak_vram_mib') or 0) for t in tasks) or None,
                min_avail_ram_gib=min((t.get('min_avail_ram_gib') or 1e9) for t in tasks) if any(t.get('min_avail_ram_gib') for t in tasks) else None,
                peak_commit_gib=max((t.get('peak_commit_gib') or 0) for t in tasks) or None,
                peak_engine_ws_gib=max((t.get('peak_engine_ws_gib') or 0) for t in tasks) or None,
                prompt_cache_pct=round(100 * sum(t['cached_tokens'] for t in tasks) / max(1, sum(t['prompt_tokens'] for t in tasks)), 1))


ap = argparse.ArgumentParser()
ap.add_argument('--root', default='F:/q4lab/agent-eval'); ap.add_argument('--labels', required=True)
ap.add_argument('--memwatch', action='append', default=[]); ap.add_argument('--out')
a = ap.parse_args()
mems = dict(m.split('=', 1) for m in a.memwatch)
R = {}
for lab in a.labels.split(','):
    dirs = sorted((Path(a.root) / lab).glob('task*'))
    by_task = {}
    for d in dirs:                      # last finished attempt per task index
        if (d / 'result.json').exists(): by_task[json.loads((d / 'result.json').read_text())['task_index']] = d
    mem = memwatch(mems.get(lab))
    tasks = [task_metrics(by_task[i], mem) for i in sorted(by_task)]
    R[lab] = dict(summary=summarize(tasks), tasks=tasks)
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(R, indent=1), encoding='utf-8')
for lab, v in R.items():
    s = v['summary']
    print(f"{lab:28s} {s['strict']} {s['total_minutes']:6.1f} min  mean {s['mean_task_s']:6.0f}s med {s['median_task_s']:6.0f}s  gen {s['generated_tokens']:7d} "
          f"(reason {s['reasoning_tokens']}) /h {s['strict_per_hour']}  calls {s['tool_calls']} inval {s['invalid_tool_calls']} refuse {s['shell_refusals']} "
          f"dec {s['decode_tok_s']} pf {s['prefill_tok_s']} maxctx {s['max_context_tokens']} failmin {s['minutes_on_failed']} toolmin {s['tool_minutes']}")
    for t in v['tasks']:
        print(f"   {t['task']:26s} {'PASS' if t['strict_passed'] else ('grader-pass' if t['grader_passed'] else 'FAIL'):11s} {t['agent_seconds']:7.1f}s req {t['requests']:3d} "
              f"calls {t['tool_calls']:3d} err {t['tool_errors']} raw {t['raw_tool_markup_in_text']} ref {t['shell_refusals']} gen {t['completion_tokens']:6d} "
              f"dec {t['decode_tok_s']} pf {t['prefill_tok_s']} ctx {t['max_context_tokens']} tests-rm {t['test_edit_review']['existing_test_lines_removed_or_replaced']} "
              f"fin {t['finish_reason']} vram {t.get('peak_vram_mib')} fp {t['first_tool_request_bytes']}")
