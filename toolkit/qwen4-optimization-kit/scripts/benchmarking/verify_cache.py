#!/usr/bin/env python3
"""Prefix-cache reuse check on an OpenAI-compatible endpoint (from the 2026-12-09 production promotion).

Three requests on a ~14K-token system prompt (a source file): (1) a first question, non-streamed; (2) the agent pattern -
the same conversation extended by the assistant's answer and a follow-up user turn, streamed with usage; (3) a branch -
the original system prompt with a different first question. Reports prompt / cached tokens and TTFT. Pass = (2) reports
cached tokens >= 90 % of request (1)'s prompt and a lower TTFT (this is how coding agents such as OpenCode reuse the cache);
(3) is informational (whether the server also reuses a shared prefix after the conversation diverged).

  python verify_cache.py --url http://127.0.0.1:8097 --model qwen4-35b-a3b [--key-file FILE]
"""
import argparse, json, time, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument('--url', required=True); ap.add_argument('--model', required=True)
ap.add_argument('--key-file'); ap.add_argument('--source', default=str(Path(__file__).resolve().parent / 'correctness.py'))
a = ap.parse_args()
key = (([l.strip() for l in open(a.key_file).read().splitlines() if l.strip()] or [''])[0]) if a.key_file else ''
src = Path(a.source).read_text(encoding='utf-8') * 3
system = 'You review Python code. Reference file follows.\n\n' + src


def req(question, stream, history=()):
    body = dict(model=a.model, messages=[{'role': 'system', 'content': system}, *history, {'role': 'user', 'content': question}],
                max_tokens=64, temperature=0, reasoning_effort='off', stream=stream)
    if stream: body['stream_options'] = {'include_usage': True}
    h = {'Content-Type': 'application/json', **({'Authorization': 'Bearer ' + key} if key else {})}
    t0, first, usage, text = time.time(), None, None, ''
    r = urllib.request.urlopen(urllib.request.Request(a.url.rstrip('/') + '/v1/chat/completions', json.dumps(body).encode(), h), timeout=900)
    if not stream:
        d = json.loads(r.read()); first = time.time(); usage = d.get('usage'); text = d['choices'][0]['message'].get('content') or ''
    else:
        for line in r:
            line = line.decode('utf-8', 'replace').strip()
            if not line.startswith('data:') or line == 'data: [DONE]': continue
            d = json.loads(line[5:])
            if d.get('usage'): usage = d['usage']
            for c in d.get('choices') or []:
                piece = (c.get('delta') or {}).get('content')
                if piece:
                    first = first or time.time(); text += piece
    return dict(prompt=usage.get('prompt_tokens'), cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
                completion=usage.get('completion_tokens'), ttft=round((first or time.time()) - t0, 2), text=text)


q1 = 'In one sentence: what does the function classify_empty check?'
r1 = req(q1, False)
r2 = req('And in one sentence: what does the function match compare?', True,
         history=({'role': 'user', 'content': q1}, {'role': 'assistant', 'content': r1['text']}))
r3 = req('In one sentence: what does the function hist build?', False)
ok = bool(r2['cached'] and r2['cached'] >= 0.9 * r1['prompt'] and r2['ttft'] < r1['ttft'])
for r in (r1, r2, r3): r['text'] = r['text'][:80]
print(json.dumps(dict(first=r1, continued_streamed=r2, branch=r3, cache_reuse_ok=ok), indent=1))
