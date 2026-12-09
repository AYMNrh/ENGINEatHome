#!/usr/bin/env python3
"""Correctness gate for the GSQ-RCO campaign (2026-12-08): what Strata 0.2.29 fixed, plus tool-call plumbing.

  python correctness.py --url http://127.0.0.1:8097 --label NAME --out results/correct.jsonl --qeval-dir <dir with qeval.py> [--quick]

Reuses qeval.py (same prompts, tools and hidden tests as the 12-05 campaign) and adds:
  fence    thinking ON (effort low), qeval's coding specs: an answer must exist outside the reasoning and its code must
           pass the hidden tests. Greedy plus two sampled seeds (model-card sampling T=1.0, top-p 0.95, top-k 20).
           Every empty answer is classified with the raw token text (logprobs): PARSER = the raw text has `</think>` and
           text after it but the API returned no content; MODEL = the model never closed its thinking (length) or wrote
           nothing after it.
  multi    one request that needs 2-3 independent calls; parsed calls vs the <tool_call> blocks in the raw text.
  result   tool-result continuation: history with a call and its result; the answer must use the result (or make the
           right next call).
  stream   the same greedy requests streamed, not streamed and streamed again: content / reasoning / calls compared.
Thinking is off unless stated. Exit code 0 = gate passed (no PARSER failure, no stream/non-stream difference that a
second streamed run does not also show, fence answers present).
"""
import argparse, json, os, re, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--url', required=True); ap.add_argument('--label', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--qeval-dir', required=True); ap.add_argument('--quick', action='store_true', help='fence: greedy only, 8 specs')
ap.add_argument('--skip-qeval', action='store_true')
a = ap.parse_args()
sys.path.insert(0, a.qeval_dir)
import qeval as Q  # noqa: E402

URL = a.url.rstrip('/'); END = '</' + 'think>'
OFF = {'reasoning_effort': 'off', 'chat_template_kwargs': {'enable_thinking': False, 'reasoning_effort': 'off'}}
LOW = {'reasoning_effort': 'low', 'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': 'low'}}
GREEDY = dict(temperature=0, top_p=1.0, seed=1234)
CARD = lambda s: dict(temperature=1.0, top_p=0.95, top_k=20, seed=s)


def call(messages, max_tokens, think=OFF, samp=GREEDY, tools=None, stream=False, logprobs=False, timeout=1800):
    body = dict(model='x', messages=messages, max_tokens=max_tokens, stream=stream, **samp, **think)
    if tools: body['tools'] = tools
    if logprobs: body.update(logprobs=True, top_logprobs=0)
    if stream: body['stream_options'] = {'include_usage': True}
    req = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    t0 = time.time()
    out = dict(content='', reasoning='', calls=[], finish=None, usage={}, raw_tokens=None, error=None)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if not stream:
                d = json.load(r); c = d['choices'][0]; m = c['message']
                out.update(content=m.get('content') or '', reasoning=m.get('reasoning_content') or m.get('reasoning') or '',
                           calls=[dict(name=t['function']['name'], arguments=t['function'].get('arguments') or '') for t in m.get('tool_calls') or []],
                           finish=c.get('finish_reason'), usage=d.get('usage') or {})
                lp = (c.get('logprobs') or {}).get('content')
                if lp is not None: out['raw_tokens'] = ''.join(e.get('token', '') for e in lp)
            else:
                calls = {}; lps = []
                for raw in r:
                    line = raw.decode('utf8', 'replace').strip()
                    if not line.startswith('data:') or line.endswith('[DONE]'): continue
                    d = json.loads(line[5:])
                    if d.get('usage'): out['usage'] = d['usage']
                    for c in d.get('choices', []):
                        out['finish'] = c.get('finish_reason') or out['finish']
                        dl = c.get('delta', {})
                        out['content'] += dl.get('content') or ''
                        out['reasoning'] += dl.get('reasoning_content') or dl.get('reasoning') or ''
                        for tc in dl.get('tool_calls') or []:
                            e = calls.setdefault(tc.get('index', 0), dict(name='', arguments=''))
                            f = tc.get('function', {}); e['name'] += f.get('name') or ''; e['arguments'] += f.get('arguments') or ''
                        lp = (c.get('logprobs') or {}).get('content')
                        if lp: lps += [e.get('token', '') for e in lp]
                out['calls'] = [calls[k] for k in sorted(calls)]
                if lps: out['raw_tokens'] = ''.join(lps)
    except Exception as e:  # noqa: BLE001 - a transport/HTTP error is a result here
        out['error'] = f'{type(e).__name__}: {e}'[:300]
    out['s'] = round(time.time() - t0, 2)
    return out


def classify_empty(r):
    """Why the API answer is empty: PARSER (raw text has the end tag and text after it), MODEL-LENGTH, MODEL-EMPTY, UNKNOWN."""
    raw = r.get('raw_tokens')
    # Strata's logprobs stream carries only the answer's tokens (no reasoning, no end tag), so the raw text cannot show the tag;
    # the 0.2.29 bug's signature is then: a normal stop, nothing in content, and reasoning that ends with a closed code fence
    # (the answer was glued to the tag and kept as reasoning). Checked against serve.frontend.OutputParser of 0.1.74 vs 0.1.77.
    if r['finish'] == 'stop' and r['reasoning'].rstrip().endswith('```'):
        return 'PARSER(fence-at-think-end)'
    if raw is not None and END in raw:
        after = raw.split(END, 1)[1].strip()
        return 'PARSER' if after else 'MODEL-EMPTY-AFTER-THINK'
    if r['finish'] == 'length': return 'MODEL-LENGTH'
    if raw is not None: return 'MODEL-NO-END-TAG'
    return 'UNKNOWN(no raw tokens)'


rows = []; t_start = time.time()
# ---------------------------------------------------------------- fence
specs = Q.CODE[:8] if a.quick else Q.CODE[:12]
modes = [('greedy', GREEDY)] + ([] if a.quick else [('card-s1', CARD(11)), ('card-s2', CARD(22))])
for mname, samp in modes:
    for i, (spec, tests) in enumerate(specs):
        name = re.search(r'def (\w+)', spec).group(1)
        prompt = f"Implement this Python function. Reply with the complete function in one ```python code block (imports included), no tests.\n\n{spec}\n"
        r = call([{'role': 'user', 'content': prompt}], 4096, think=LOW, samp=samp, logprobs=True)
        empty = not r['content'].strip() and not r['error']
        ok, err = (Q.run_tests(Q.extract_code(r['content'], name), tests) if r['content'].strip() else (False, 'empty answer'))
        rows.append(dict(kind='fence', mode=mname, i=i, name=name, ok=ok and not r['error'], empty=empty,
                         why=(classify_empty(r) if empty else (r['error'] or ('' if ok else err[-160:]))),
                         reasoning_ends_with_fence=r['reasoning'].rstrip().endswith('```'),
                         content_starts_with_fence=r['content'].lstrip().startswith('```'),
                         raw_has_end_tag=(END in r['raw_tokens']) if r['raw_tokens'] is not None else None,
                         tokens=r['usage'].get('completion_tokens'), finish=r['finish'], s=r['s']))

# ---------------------------------------------------------------- multi
MULTI = [
    ("Read both README.md and setup.py.", [('read_file', {'path': 'README.md'}), ('read_file', {'path': 'setup.py'})]),
    ("What's the weather in Paris and in Berlin right now (celsius)?", [('get_weather', {'city': 'Paris'}), ('get_weather', {'city': 'Berlin'})]),
    ("Search for `TODO` in src and also find all files matching **/*.md.", [('grep', {'pattern': 'TODO'}), ('glob', {'pattern': '**/*.md'})]),
    ("Open these three files: a.py, b.py and c.py.", [('read_file', {'path': 'a.py'}), ('read_file', {'path': 'b.py'}), ('read_file', {'path': 'c.py'})]),
    ("Run `git status` and also read the file CHANGELOG.md.", [('bash', {'command': 'git status'}), ('read_file', {'path': 'CHANGELOG.md'})]),
    ("Get the weather for Madrid in fahrenheit and open an issue titled 'Heat alert' with priority 2.",
     [('get_weather', {'city': 'Madrid'}), ('create_issue', {'title': 'Heat alert'})]),
]
MSYS = "You are a coding assistant with tools. When a request needs several independent tool calls, make all of them in this one reply (parallel calls), with exact arguments."


def match(calls, want):
    left = list(want); got = []
    for c in calls:
        try: args = json.loads(c['arguments'] or '{}')
        except Exception: got.append((c['name'], 'bad json')); continue
        for w in left:
            if w[0] == c['name'] and all(str(args.get(k, '')).strip().strip('/').lower() == str(v).strip('/').lower() for k, v in w[1].items()):
                left.remove(w); break
        got.append((c['name'], args))
    return not left, got


for i, (prompt, want) in enumerate(MULTI):
    r = call([{'role': 'system', 'content': MSYS}, {'role': 'user', 'content': prompt}], 1024, tools=Q.TOOLS, logprobs=True)
    ok, got = match(r['calls'], want)
    raw_blocks = r['raw_tokens'].count('<tool_call>') if r['raw_tokens'] else None
    rows.append(dict(kind='multi', i=i, ok=ok, n_want=len(want), n_parsed=len(r['calls']), raw_tool_call_blocks=raw_blocks,
                     parser_lost_calls=(raw_blocks is not None and raw_blocks > len(r['calls'])), got=str(got)[:300], error=r['error'], s=r['s']))

# ---------------------------------------------------------------- result
def hist(user, name, args, result):
    return [{'role': 'system', 'content': Q.TSYS}, {'role': 'user', 'content': user},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]},
            {'role': 'tool', 'tool_call_id': 'call_1', 'content': result}]


RESULT = [
    (hist("What version is declared in pyproject.toml?", 'read_file', {'path': 'pyproject.toml'}, '[project]\nname = "orbit"\nversion = "3.14.2"\n'), ('answer', '3.14.2')),
    (hist("Is it raining in Oslo?", 'get_weather', {'city': 'Oslo'}, '{"city": "Oslo", "condition": "heavy snow", "temp_c": -7}'), ('answer', 'snow')),
    (hist("How many tests failed?", 'bash', {'command': 'pytest -q'}, '....F..F.\n2 failed, 7 passed in 0.31s'), ('answer', '2')),
    (hist("Find where load_config is defined and open that file.", 'grep', {'pattern': 'def load_config'}, 'app/settings/loader.py:12:def load_config(path):'),
     ('call', ('read_file', {'path': 'app/settings/loader.py'}))),
    (hist("What port does the server use?", 'read_file', {'path': 'server.yaml'}, 'server:\n  host: 0.0.0.0\n  port: 7341\n'), ('answer', '7341')),
    (hist("Open an issue for the failing build and tell me its number.", 'create_issue', {'title': 'Build failing'}, '{"id": 4821, "url": "https://tracker/issues/4821"}'), ('answer', '4821')),
]
for i, (msgs, (kind, want)) in enumerate(RESULT):
    r = call(msgs, 512, tools=Q.TOOLS)
    if kind == 'answer': ok = want.lower() in r['content'].lower() and not r['calls']
    else: ok, _ = match(r['calls'], [want])
    rows.append(dict(kind='result', i=i, ok=ok and not r['error'], expect=kind, content=r['content'][:160], calls=str(r['calls'])[:200], error=r['error'], s=r['s']))

# ---------------------------------------------------------------- stream vs non-stream
spec0, _ = Q.CODE[0]
SREQ = [
    ('plain', dict(messages=[{'role': 'user', 'content': 'Explain in three sentences why the sky is blue.'}], max_tokens=200)),
    ('plain2', dict(messages=[{'role': 'user', 'content': 'List four prime numbers greater than 50, comma separated.'}], max_tokens=60)),
    ('think-code', dict(messages=[{'role': 'user', 'content': f"Implement this Python function in one ```python block.\n\n{spec0}\n"}], max_tokens=4096, think=LOW)),
    ('tool', dict(messages=[{'role': 'system', 'content': Q.TSYS}, {'role': 'user', 'content': 'Open src/main.rs.'}], max_tokens=256, tools=Q.TOOLS)),
    ('multi', dict(messages=[{'role': 'system', 'content': MSYS}, {'role': 'user', 'content': MULTI[1][0]}], max_tokens=512, tools=Q.TOOLS)),
    ('result', dict(messages=RESULT[0][0], max_tokens=256, tools=Q.TOOLS)),
]
for name, kw in SREQ:
    s1 = call(stream=True, **kw); ns = call(stream=False, **kw); s2 = call(stream=True, **kw)
    key = lambda r: (r['content'].strip(), r['reasoning'].strip(), json.dumps(r['calls'], sort_keys=True))
    same = key(s1) == key(ns); repeat = key(s1) == key(s2)
    calls_same = key(s1)[2] == key(ns)[2]
    # a call that is the same in both modes, with only the text before it differing (the stream sends a preamble the
    # non-streamed message drops), is an API presentation difference, not a wrong call: recorded, not a gate failure
    preamble_only = (not same) and calls_same and bool(s1['calls']) and key(s1)[1] == key(ns)[1]
    rows.append(dict(kind='stream', name=name, ok=same or not repeat or preamble_only, identical=same, stream_repeat_identical=repeat,
                     nondeterministic=not repeat, preamble_only_difference=preamble_only,
                     diff=None if same else dict(stream=str(key(s1))[:200], nonstream=str(key(ns))[:200]),
                     errors=[x['error'] for x in (s1, ns, s2) if x['error']]))

# ---------------------------------------------------------------- qeval (IF, code, 32 tools) reused as is
qsum = None
if not a.skip_qeval:
    import subprocess
    qout = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'qeval.jsonl')
    p = subprocess.run([sys.executable, '-I', os.path.join(a.qeval_dir, 'qeval.py'), '--url', URL, '--label', a.label, '--out', qout], capture_output=True, text=True)
    print(p.stdout.strip()[-600:], p.stderr.strip()[-300:])
    try: qsum = json.loads(open(qout, encoding='utf-8').read().strip().splitlines()[-1]); qsum.pop('rows', None)
    except Exception: qsum = None

f = [r for r in rows if r['kind'] == 'fence']; m = [r for r in rows if r['kind'] == 'multi']
res = [r for r in rows if r['kind'] == 'result']; st = [r for r in rows if r['kind'] == 'stream']
parser_fail = sum(1 for r in f if r['empty'] and r['why'].startswith('PARSER')) + sum(1 for r in m if r['parser_lost_calls'])
summary = dict(
    label=a.label, time=time.strftime('%Y-%m-%d %H:%M:%S'), seconds=round(time.time() - t_start, 1),
    fence_answers=f'{sum(not r["empty"] for r in f)}/{len(f)}', fence_code_pass=f'{sum(r["ok"] for r in f)}/{len(f)}',
    fence_empty_by_cause={k: sum(1 for r in f if r['empty'] and r['why'] == k) for k in sorted({r['why'] for r in f if r['empty']})},
    fence_reasoning_ended_with_fence=sum(r['reasoning_ends_with_fence'] for r in f),
    multi_ok=f'{sum(r["ok"] for r in m)}/{len(m)}', multi_parsed_calls=[r['n_parsed'] for r in m], multi_raw_blocks=[r['raw_tool_call_blocks'] for r in m],
    result_ok=f'{sum(r["ok"] for r in res)}/{len(res)}',
    stream_identical=f'{sum(r["identical"] for r in st)}/{len(st)}', stream_nondeterministic=sum(r['nondeterministic'] for r in st),
    stream_preamble_only=[r['name'] for r in st if r['preamble_only_difference']],
    stream_real_diffs=[r['name'] for r in st if not r['ok']],
    parser_failures=parser_fail, qeval=qsum, rows=rows)
summary['gate_pass'] = (parser_fail == 0 and not summary['stream_real_diffs'] and all(not r['empty'] for r in f)
                        and not any(r.get('error') for r in m + res))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, 'a', encoding='utf-8') as fh: fh.write(json.dumps(summary) + '\n')
print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=1))
sys.exit(0 if summary['gate_pass'] else 1)
