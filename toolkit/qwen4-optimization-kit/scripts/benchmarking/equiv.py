#!/usr/bin/env python3
"""Output-equivalence probe (GSQ-RCO campaign, 2026-12-08): the same greedy requests against a server, answers saved for an
offline comparison between drafters (none / old MTP / new MTP / DFlash2), ideally all started with --deterministic.

  python equiv.py --url http://127.0.0.1:8097 --label NAME --out results/equiv.jsonl --qeval-dir <dir with qeval.py>
  python equiv.py --compare results/equiv.jsonl --ref NAME          (table: identical answers / first differing character)
"""
import argparse, json, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--url'); ap.add_argument('--label'); ap.add_argument('--out'); ap.add_argument('--qeval-dir')
ap.add_argument('--compare'); ap.add_argument('--ref')
a = ap.parse_args()
OFF = {'reasoning_effort': 'off', 'chat_template_kwargs': {'enable_thinking': False, 'reasoning_effort': 'off'}}

if a.compare:
    rows = [json.loads(l) for l in open(a.compare, encoding='utf-8')]
    by = {r['label']: r for r in rows}
    ref = by[a.ref]
    for lab, r in by.items():
        same = 0; firsts = []; calls_same = 0; n = len(ref['answers'])
        for x, y in zip(ref['answers'], r['answers']):
            if x['text'] == y['text'] and x['calls'] == y['calls']: same += 1
            else:
                k = next((i for i, (p, q) in enumerate(zip(x['text'], y['text'])) if p != q), min(len(x['text']), len(y['text'])))
                firsts.append(k)
            calls_same += x['calls'] == y['calls']
        tps = [ans['tok_s'] for ans in r['answers'] if ans.get('tok_s')]
        print(f"{lab:28s} identical {same}/{n}  tool calls identical {calls_same}/{n}  first diff at chars {sorted(firsts)[:8]}  "
              f"median decode {sorted(tps)[len(tps)//2] if tps else 0:.1f} tok/s")
    sys.exit()

sys.path.insert(0, a.qeval_dir)
import qeval as Q  # noqa: E402
PROMPTS = [
    "Explain how a hash map handles collisions. About 150 words.",
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring.",
    "List the planets of the solar system in order, one per line, with one fact each.",
    "What are the main differences between TCP and UDP? Use a markdown table.",
    "Write a bash script that finds the 10 largest files under the current directory.",
    "Summarize the plot of Romeo and Juliet in five sentences.",
    "Give a JSON object describing a book with title, author, year and a list of three tags. Output only JSON.",
    "Explain the CAP theorem to a junior engineer.",
    "Write a SQL query that returns the top 5 customers by total order value from tables customers(id, name) and orders(id, customer_id, total).",
    "Translate into German: 'The weather is nice today, so we are going for a walk in the park.'",
    "Write a C function that reverses a string in place.",
    "Describe three common causes of memory leaks in long-running services.",
]
TOOLP = ["Open src/main.rs.", "What's the weather in Lisbon right now, in celsius?",
         "Open an issue titled 'Crash on startup' with labels bug and urgent, priority 1.", "Run the command `pytest -q tests/test_api.py`."]
answers = []
for i, p in enumerate(PROMPTS + TOOLP):
    tool = i >= len(PROMPTS)
    msgs = ([{'role': 'system', 'content': Q.TSYS}] if tool else []) + [{'role': 'user', 'content': p}]
    body = dict(model='x', messages=msgs, max_tokens=256, temperature=0, top_p=1.0, seed=1234, stream=False, **OFF)
    if tool: body['tools'] = Q.TOOLS
    t0 = time.time()
    with urllib.request.urlopen(urllib.request.Request(a.url.rstrip('/') + '/v1/chat/completions', json.dumps(body).encode(),
                                                       {'Content-Type': 'application/json'}), timeout=900) as r:
        d = json.load(r)
    m = d['choices'][0]['message']; tm = d.get('timings') or {}
    answers.append(dict(i=i, text=m.get('content') or '', calls=[(c['function']['name'], c['function'].get('arguments')) for c in m.get('tool_calls') or []],
                        tokens=(d.get('usage') or {}).get('completion_tokens'), s=round(time.time() - t0, 2),
                        tok_s=tm.get('predicted_per_second'), draft_n=tm.get('draft_n'), draft_n_accepted=tm.get('draft_n_accepted')))
with open(a.out, 'a', encoding='utf-8') as f:
    f.write(json.dumps(dict(label=a.label, time=time.strftime('%Y-%m-%d %H:%M:%S'), answers=answers)) + '\n')
print(a.label, 'answers', len(answers), 'tokens', sum(x['tokens'] or 0 for x in answers))
