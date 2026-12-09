#!/usr/bin/env python3
"""API smoke test for any OpenAI-compatible endpoint: does the server answer correctly before you benchmark it?

Checks (thinking off unless noted, greedy):
  models     /v1/models lists a model (confirms you reached the engine you meant to start)
  plain      a short exact answer
  stream     the same request streamed: chunks arrive, content matches the non-streamed answer's start
  usage      the response reports prompt / completion token usage
  tool       a forced single tool call is parsed into `tool_calls` with valid JSON arguments
  result     tool-result continuation: the answer uses the tool's output
  fence      thinking ON + a code request: the answer (outside the reasoning) contains a ``` code block
             (catches the 'empty answer after a code fence' serving-layer bug fixed in Strata 0.1.77)

  python smoke_test.py --url http://127.0.0.1:8097 [--model qwen4-35b-a3b] [--api-key-file FILE] [--json out.json]
Exit code 0 = all checks passed. Standard library only.
"""
import argparse, json, sys, time, urllib.request

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--url', default='http://127.0.0.1:8097')
ap.add_argument('--model', help='model id (default: the first one /v1/models lists)')
ap.add_argument('--api-key-file', help='file containing a bearer token (for gateways); never pass keys on the command line')
ap.add_argument('--json', help='write the results here')
ap.add_argument('--timeout', type=int, default=600)
a = ap.parse_args()
URL = a.url.rstrip('/')
KEY = (([l.strip() for l in open(a.api_key_file).read().splitlines() if l.strip()] or [''])[0]) if a.api_key_file else ''
OFF = {'reasoning_effort': 'off', 'chat_template_kwargs': {'enable_thinking': False, 'reasoning_effort': 'off'}}
LOW = {'reasoning_effort': 'low', 'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': 'low'}}
TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Current weather for a city',
          'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]


def headers():
    h = {'Content-Type': 'application/json'}
    if KEY: h['Authorization'] = 'Bearer ' + KEY
    return h


def get(path):
    with urllib.request.urlopen(urllib.request.Request(URL + path, headers=headers()), timeout=30) as r:
        return json.loads(r.read().decode())


def chat(messages, max_tokens=128, think=OFF, tools=None, stream=False):
    body = dict(model=MODEL, messages=messages, max_tokens=max_tokens, temperature=0, stream=stream, **think)
    if tools: body['tools'] = tools
    if stream: body['stream_options'] = {'include_usage': True}
    req = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(body).encode(), headers())
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=a.timeout) as r:
        if not stream:
            d = json.loads(r.read().decode()); d['_s'] = time.time() - t0; return d
        chunks, content, usage = 0, '', None
        for line in r:
            line = line.decode().strip()
            if not line.startswith('data:') or line == 'data: [DONE]': continue
            d = json.loads(line[5:])
            chunks += 1
            usage = d.get('usage') or usage
            for c in d.get('choices', []):
                content += (c.get('delta') or {}).get('content') or ''
        return dict(chunks=chunks, content=content, usage=usage, _s=time.time() - t0)


results = []


def check(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, f'{type(e).__name__}: {e}'[:300]
    results.append(dict(check=name, ok=ok, detail=detail))
    print(f'{"PASS" if ok else "FAIL"}  {name:7s} {detail}')


models = get('/v1/models')
MODEL = a.model or models['data'][0]['id']
check('models', lambda: (bool(models.get('data')), f'model={MODEL}'))
plain = {}


def t_plain():
    d = chat([{'role': 'user', 'content': 'Reply with exactly: smoke ok'}], 32)
    plain.update(d)
    txt = (d['choices'][0]['message'].get('content') or '').strip()
    return 'smoke ok' in txt.lower(), f'{txt!r} in {d["_s"]:.1f}s'


def t_stream():
    s = chat([{'role': 'user', 'content': 'Reply with exactly: smoke ok'}], 32, stream=True)
    return s['chunks'] > 0 and 'smoke ok' in s['content'].lower(), f'{s["chunks"]} chunks, {s["content"]!r}, usage={bool(s["usage"])}'


def t_usage():
    u = plain.get('usage') or {}
    return bool(u.get('prompt_tokens')) and bool(u.get('completion_tokens')), str(u)


def t_tool():
    d = chat([{'role': 'user', 'content': 'What is the weather in Paris? Use the tool.'}], 256, tools=TOOLS)
    m = d['choices'][0]['message']; calls = m.get('tool_calls') or []
    if not calls: return False, f'no tool call; content={m.get("content")!r}'
    f = calls[0]['function']; args = json.loads(f.get('arguments') or '{}')
    return f['name'] == 'get_weather' and 'paris' in json.dumps(args).lower(), f'{f["name"]}({args}) finish={d["choices"][0].get("finish_reason")}'


def t_result():
    msgs = [{'role': 'user', 'content': 'What is the weather in Paris? Use the tool.'},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'call_1', 'type': 'function',
             'function': {'name': 'get_weather', 'arguments': '{"city": "Paris"}'}}]},
            {'role': 'tool', 'tool_call_id': 'call_1', 'content': '{"temperature_c": 17, "sky": "light rain"}'}]
    d = chat(msgs, 200, tools=TOOLS)
    txt = d['choices'][0]['message'].get('content') or ''
    return '17' in txt, repr(txt[:120])


def t_fence():
    d = chat([{'role': 'user', 'content': 'Write a Python function add(a, b) that returns a + b. Reply with one ```python code block.'}],
             2048, think=LOW)
    m = d['choices'][0]['message']; txt = m.get('content') or ''
    return '```' in txt and 'def add' in txt, f'answer {len(txt)} chars, reasoning {len(m.get("reasoning_content") or "")} chars, finish={d["choices"][0].get("finish_reason")}'


for n, f in (('plain', t_plain), ('stream', t_stream), ('usage', t_usage), ('tool', t_tool), ('result', t_result), ('fence', t_fence)):
    check(n, f)
ok = all(r['ok'] for r in results)
print('ALL PASSED' if ok else 'SOME CHECKS FAILED: do not benchmark this endpoint until they pass')
if a.json:
    json.dump(dict(url=URL, model=MODEL, time=time.strftime('%Y-%m-%d %H:%M:%S'), passed=ok, results=results), open(a.json, 'w'), indent=1)
sys.exit(0 if ok else 1)
