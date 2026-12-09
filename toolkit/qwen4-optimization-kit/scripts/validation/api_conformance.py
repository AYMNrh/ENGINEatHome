#!/usr/bin/env python3
"""OpenAI-API conformance check for a local endpoint (a Strata server or the kit gateway). Standard library only.

  python api_conformance.py --url http://127.0.0.1:8097 [--model qwen4-gsq-gpu0] [--api-key-file KEY] [--json out.json]
  python api_conformance.py --url http://127.0.0.1:8080 --model qwen4-gsq --api-key-file KEY      (through the gateway)

Checks: GET /v1/models; chat completion; system message honoured; streaming (chunks, [DONE], usage); reasoning off
vs low (reasoning returned separately, answer present); tool call (structured tool_calls, valid JSON arguments);
tool-result continuation; response_format json_object; max_tokens respected (finish_reason "length"); a prompt
larger than the context is refused with 400 (never silently truncated); malformed JSON gets 400; auth (with a key:
a request without it gets 401); cancellation (a stream closed early leaves the server healthy and the next request
fast); isolation (two concurrent requests each get their own answer).
Exit code 0 = every check passed. The context-overflow check sends ~(context + 1K) tokens of text: skip it with
--skip-overflow on very large contexts (it takes one prefill pass).
"""
import argparse, json, socket, sys, threading, time, urllib.error, urllib.parse, urllib.request

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--url', default='http://127.0.0.1:8097'); ap.add_argument('--model')
ap.add_argument('--api-key-file'); ap.add_argument('--json'); ap.add_argument('--timeout', type=int, default=900)
ap.add_argument('--skip-overflow', action='store_true')
a = ap.parse_args()
URL = a.url.rstrip('/')
KEY = (([l.strip() for l in open(a.api_key_file).read().splitlines() if l.strip()] or [''])[0]) if a.api_key_file else ''
OFF = {'reasoning_effort': 'off', 'chat_template_kwargs': {'enable_thinking': False, 'reasoning_effort': 'off'}}
LOW = {'reasoning_effort': 'low', 'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': 'low'}}
TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Current weather for a city',
          'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
R = []


def hdr(key=True):
    h = {'Content-Type': 'application/json'}
    if key and KEY: h['Authorization'] = 'Bearer ' + KEY
    return h


def post(body, key=True, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    req = urllib.request.Request(URL + '/v1/chat/completions', data, hdr(key))
    try:
        with urllib.request.urlopen(req, timeout=a.timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or '{}')
        except Exception:
            return e.code, {}


def chat(msgs, n=128, think=OFF, **kw):
    s, d = post(dict(model=MODEL, messages=msgs, max_tokens=n, temperature=0, **think, **kw))
    if s != 200: raise RuntimeError(f'HTTP {s}: {str(d)[:200]}')
    return d


def check(name, fn):
    try:
        ok, det = fn()
    except Exception as e:
        ok, det = False, f'{type(e).__name__}: {e}'[:300]
    R.append(dict(check=name, ok=ok, detail=det)); print(f'{"PASS" if ok else "FAIL"}  {name:14s} {det}', flush=True)


def t_models():
    req = urllib.request.Request(URL + '/v1/models', headers=hdr())
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read().decode())
    ids = [m['id'] for m in d.get('data', [])]
    return bool(ids), f'models={ids}'


def t_basic():
    d = chat([{'role': 'user', 'content': 'Reply with exactly: pong'}], 16)
    t = d['choices'][0]['message'].get('content') or ''
    return 'pong' in t.lower(), repr(t[:60])


def t_system():
    d = chat([{'role': 'system', 'content': 'Always answer in UPPERCASE letters only.'}, {'role': 'user', 'content': 'Say hello world.'}], 24)
    t = d['choices'][0]['message'].get('content') or ''
    return t.strip() != '' and t.upper() == t, repr(t[:60])


def t_stream():
    body = dict(model=MODEL, messages=[{'role': 'user', 'content': 'Count from 1 to 5.'}], max_tokens=64, temperature=0, stream=True,
                stream_options={'include_usage': True}, **OFF)
    req = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(body).encode(), hdr())
    n, done, usage, text = 0, False, None, ''
    with urllib.request.urlopen(req, timeout=a.timeout) as r:
        for line in r:
            line = line.decode().strip()
            if line == 'data: [DONE]': done = True; continue
            if not line.startswith('data:'): continue
            d = json.loads(line[5:]); n += 1; usage = d.get('usage') or usage
            for c in d.get('choices', []): text += (c.get('delta') or {}).get('content') or ''
    return n > 1 and done and '5' in text, f'{n} chunks, [DONE]={done}, usage={bool(usage)}'


def t_reasoning():
    d0 = chat([{'role': 'user', 'content': 'What is 17*3? Answer with the number.'}], 64, OFF)
    d1 = chat([{'role': 'user', 'content': 'What is 17*3? Answer with the number.'}], 1024, LOW)
    m0, m1 = d0['choices'][0]['message'], d1['choices'][0]['message']
    ok = '51' in (m0.get('content') or '') and '51' in (m1.get('content') or '')
    return ok, f'off: reasoning {len(m0.get("reasoning_content") or "")} chars; low: reasoning {len(m1.get("reasoning_content") or "")} chars, answer {m1.get("content")!r:.40}'


def t_tool():
    d = chat([{'role': 'user', 'content': 'What is the weather in Paris? Use the tool.'}], 256, tools=TOOLS)
    calls = d['choices'][0]['message'].get('tool_calls') or []
    if not calls: return False, 'no tool_calls'
    args = json.loads(calls[0]['function']['arguments'] or '{}')
    return calls[0]['function']['name'] == 'get_weather' and 'paris' in json.dumps(args).lower(), f'{calls[0]["function"]["name"]}({args}) finish={d["choices"][0].get("finish_reason")}'


def t_result():
    msgs = [{'role': 'user', 'content': 'What is the weather in Paris? Use the tool.'},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city":"Paris"}'}}]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': '{"temperature_c": 17, "sky": "light rain"}'}]
    t = chat(msgs, 200, tools=TOOLS)['choices'][0]['message'].get('content') or ''
    return '17' in t, repr(t[:80])


def t_json():
    d = chat([{'role': 'user', 'content': 'Return a JSON object with keys "name" (string) and "age" (integer).'}], 128,
             response_format={'type': 'json_object'})
    t = d['choices'][0]['message'].get('content') or ''
    obj = json.loads(t)
    return isinstance(obj, dict) and 'name' in obj, t[:80]


def t_maxtokens():
    d = chat([{'role': 'user', 'content': 'Write a long story about a lighthouse.'}], 12)
    return d['choices'][0].get('finish_reason') == 'length' and d['usage']['completion_tokens'] <= 13, \
        f'finish={d["choices"][0].get("finish_reason")} completion_tokens={d["usage"]["completion_tokens"]}'


def t_overflow():
    ctx = CTX or 262144
    s, d = post(dict(model=MODEL, messages=[{'role': 'user', 'content': 'word ' * (ctx + 1024)}], max_tokens=8, **OFF))
    return s == 400, f'HTTP {s} for ~{ctx + 1024} tokens against context {ctx}: {str(d)[:100]}'


def t_badjson():
    s, _ = post(None, raw=b'{"model": ')
    return s == 400, f'HTTP {s}'


def t_auth():
    if not KEY: return True, 'no key configured (local only); skipped'
    s, _ = post(dict(model=MODEL, messages=[{'role': 'user', 'content': 'hi'}], max_tokens=4), key=False)
    return s == 401, f'without key: HTTP {s}'


def t_cancel():
    u = urllib.parse.urlsplit(URL)
    body = json.dumps(dict(model=MODEL, messages=[{'role': 'user', 'content': 'Write 500 words about rivers.'}], max_tokens=800,
                           stream=True, **OFF)).encode()
    s = socket.create_connection((u.hostname, u.port or 80), timeout=60)
    head = f'POST /v1/chat/completions HTTP/1.1\r\nHost: {u.hostname}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n'
    if KEY: head += f'Authorization: Bearer {KEY}\r\n'
    s.sendall((head + '\r\n').encode() + body)
    got = b''
    while got.count(b'data:') < 5:
        got += s.recv(4096)
    s.close()                                     # the client goes away mid-answer
    time.sleep(2)
    t0 = time.time()
    d = chat([{'role': 'user', 'content': 'Reply with exactly: ok'}], 8)
    return time.time() - t0 < 30, f'next request answered in {time.time() - t0:.1f} s after a cancelled stream ({d["choices"][0]["message"].get("content")!r})'


def t_isolation():
    out = {}
    def one(tag):
        out[tag] = chat([{'role': 'user', 'content': f'Repeat this code word exactly once and nothing else: {tag}'}], 24)['choices'][0]['message'].get('content') or ''
    th = [threading.Thread(target=one, args=(t,)) for t in ('ALPHA-7781', 'BRAVO-2290')]
    for t in th: t.start()
    for t in th: t.join()
    ok = 'ALPHA-7781' in out.get('ALPHA-7781', '') and 'BRAVO-2290' in out.get('BRAVO-2290', '') and \
        'BRAVO' not in out.get('ALPHA-7781', '') and 'ALPHA' not in out.get('BRAVO-2290', '')
    return ok, str(out)[:160]


req = urllib.request.Request(URL + '/v1/models', headers=hdr())
with urllib.request.urlopen(req, timeout=30) as r:
    md = json.loads(r.read().decode())
MODEL = a.model or md['data'][0]['id']
CTX = next((m.get('max_model_len') or m.get('context_length') for m in md['data'] if m['id'] == MODEL), None)
print(f'endpoint {URL}  model {MODEL}  context {CTX}')
for n, f in (('models', t_models), ('basic', t_basic), ('system', t_system), ('stream', t_stream), ('reasoning', t_reasoning),
             ('tool_call', t_tool), ('tool_result', t_result), ('json_object', t_json), ('max_tokens', t_maxtokens),
             ('bad_json', t_badjson), ('auth', t_auth), ('cancellation', t_cancel), ('isolation', t_isolation)):
    check(n, f)
if not a.skip_overflow:
    check('ctx_overflow', t_overflow)
ok = all(r['ok'] for r in R)
print('ALL PASSED' if ok else 'SOME CHECKS FAILED')
if a.json:
    json.dump(dict(url=URL, model=MODEL, context=CTX, passed=ok, results=R, time=time.strftime('%Y-%m-%d %H:%M:%S')), open(a.json, 'w'), indent=1)
sys.exit(0 if ok else 1)
