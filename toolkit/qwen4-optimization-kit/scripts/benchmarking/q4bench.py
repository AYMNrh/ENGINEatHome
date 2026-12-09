#!/usr/bin/env python3
"""q4bench - engine-agnostic long-context agent benchmark for an OpenAI-compatible server (stdlib only).

Runs on the SAME machine as the server, so it can sample the system while requests run.

  python3 q4bench.py --url http://127.0.0.1:8094 --label NAME --out results.jsonl \
      --corpus <dir with source files> --depths 4096,16384,32768,65536 [--agent] [--tools] [--pid PID]
  (authenticated endpoint or gateway: set Q4BENCH_API_KEY or OPENAI_API_KEY in the environment; sent as a Bearer token)

Per request it records: actual prompt tokens, cached tokens, TTFT, prefill tok/s (fresh tokens / TTFT),
sustained decode tok/s (tokens after the first / time after the first), generated tokens.
Per test it records system peaks/deltas: VRAM, GPU power, PCIe rx/tx MB/s (nvidia-smi dmon), process RSS,
system RAM used, major page faults (/proc/vmstat), disk read MiB (/proc/diskstats), plus strict needle retrieval.
All comparable tests use identical prompts (seeded), identical generation caps and temperature 0, thinking off.
"""
import argparse, json, os, random, re, subprocess, sys, threading, time, urllib.request
try:
    import psutil
except ImportError:
    psutil = None

THINK_OFF = {"reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}


# ---------------------------------------------------------------- system sampler
class Sampler:
    def __init__(self, pid=None, disk=None):
        self.pid, self.disk, self.stop_ev, self.rows = pid, disk, threading.Event(), []
        self.dmon = None

    @staticmethod
    def _vmstat(key):
        try:
            for line in open('/proc/vmstat'):
                k, v = line.split()
                if k == key: return int(v)
        except OSError: pass
        return 0

    def _disk_read_sectors(self):
        if psutil and not os.path.exists('/proc/self'):
            try: return psutil.disk_io_counters().read_bytes // 512
            except Exception: return 0
        tot = 0
        try:
            for line in open('/proc/diskstats'):
                p = line.split()
                name = p[2]
                if self.disk and name != self.disk: continue
                if not self.disk and not re.fullmatch(r'(sd[a-z]+|nvme\d+n\d+|vd[a-z]+)', name): continue
                tot += int(p[5])
        except OSError: pass
        return tot

    def _rss_gib(self):
        if not self.pid: return 0.0
        if psutil and not os.path.exists('/proc/self'):
            try: return psutil.Process(self.pid).memory_info().rss / 2**30
            except Exception: return 0.0
        try:
            for line in open(f'/proc/{self.pid}/status'):
                if line.startswith('VmRSS:'): return int(line.split()[1]) / 2**20
        except OSError: pass
        return 0.0

    @staticmethod
    def _mem_used_gib():
        if psutil and not os.path.exists('/proc/self'):
            v = psutil.virtual_memory(); return (v.total - v.available) / 2**30
        m = {}
        try:
            for line in open('/proc/meminfo'):
                k, v = line.split(':'); m[k] = int(v.split()[0])
            return (m['MemTotal'] - m['MemAvailable']) / 2**20
        except Exception: return 0.0

    def start(self):
        self.t0 = time.time()
        self.flt0, self.dsk0 = self._vmstat('pgmajfault'), self._disk_read_sectors()
        try:
            self.dmon = subprocess.Popen(['nvidia-smi', 'dmon', '-s', 'pcmt', '-d', '1'], stdout=subprocess.PIPE, text=True)
            threading.Thread(target=self._read_dmon, daemon=True).start()
        except FileNotFoundError: self.dmon = None
        threading.Thread(target=self._loop, daemon=True).start()
        return self

    def _read_dmon(self):
        self.dm = []
        for line in self.dmon.stdout:
            if line.startswith('#'):
                if 'gpu' in line and not hasattr(self, 'dm_cols'): self.dm_cols = line[1:].split()
                continue
            p = line.split()
            if p and hasattr(self, 'dm_cols'): self.dm.append(dict(zip(self.dm_cols, p)))

    def _loop(self):
        while not self.stop_ev.is_set():
            vram = 0
            try:
                vram = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                          capture_output=True, text=True, timeout=5).stdout.split()[0])
            except Exception: pass
            self.rows.append((time.time() - self.t0, vram, self._rss_gib(), self._mem_used_gib()))
            self.stop_ev.wait(1.0)

    def stop(self):
        self.stop_ev.set()
        if self.dmon: self.dmon.terminate()
        time.sleep(0.2)
        num = lambda d, k: float(d.get(k, '0').replace('-', '0') or 0)
        dm = getattr(self, 'dm', [])
        return dict(
            vram_peak_mib=max((r[1] for r in self.rows), default=0),
            rss_peak_gib=round(max((r[2] for r in self.rows), default=0), 2),
            sys_ram_used_peak_gib=round(max((r[3] for r in self.rows), default=0), 2),
            major_faults=self._vmstat('pgmajfault') - self.flt0,
            disk_read_mib=round((self._disk_read_sectors() - self.dsk0) * 512 / 2**20, 1),
            power_peak_w=max((num(d, 'pwr') for d in dm), default=0),
            power_mean_w=round(sum(num(d, 'pwr') for d in dm) / len(dm), 1) if dm else 0,
            pcie_rx_peak_mbs=max((num(d, 'rxpci') for d in dm), default=0),
            pcie_tx_peak_mbs=max((num(d, 'txpci') for d in dm), default=0),
            pcie_rx_mean_mbs=round(sum(num(d, 'rxpci') for d in dm) / len(dm), 1) if dm else 0,
            sm_clock_mean=round(sum(num(d, 'sm') for d in dm) / len(dm)) if dm else 0,
            gpu_temp_peak_c=max((num(d, 'gtemp') for d in dm), default=0),
            power_limit_w=float(subprocess.run(['nvidia-smi', '--query-gpu=power.limit', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0] or 0))


# ---------------------------------------------------------------- client
class Client:
    def __init__(self, url, model=None):
        self.url = url.rstrip('/')
        key = os.environ.get('Q4BENCH_API_KEY') or os.environ.get('OPENAI_API_KEY') or ''
        self.hdr = {'Content-Type': 'application/json', **({'Authorization': 'Bearer ' + key} if key else {})}
        if model is None:
            try: model = json.load(urllib.request.urlopen(urllib.request.Request(self.url + '/v1/models', headers=self.hdr), timeout=30))['data'][0]['id']
            except Exception: model = 'local'
        self.model = model

    def chat(self, messages, max_tokens, tools=None, extra=None, timeout=7200):
        body = dict(model=self.model, messages=messages, max_tokens=max_tokens, temperature=0, top_p=1.0, seed=1234, stream=True,
                    stream_options={"include_usage": True}, **THINK_OFF)
        if tools: body['tools'] = tools
        if extra: body.update(extra)
        req = urllib.request.Request(self.url + '/v1/chat/completions', json.dumps(body).encode(), self.hdr)
        t0 = time.time(); t_first = None; text = []; reasoning = []; usage = None; timings = None; ntok = 0; finish = None
        tool_calls = {}
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode('utf8', 'replace').strip()
                if not line.startswith('data:') or line.endswith('[DONE]'): continue
                d = json.loads(line[5:])
                if d.get('usage'): usage = d['usage']
                if d.get('timings'): timings = d['timings']
                for c in d.get('choices', []):
                    finish = c.get('finish_reason') or finish
                    dl = c.get('delta', {})
                    piece = (dl.get('content') or '') + (dl.get('reasoning_content') or '')
                    for tc in dl.get('tool_calls') or []:
                        e = tool_calls.setdefault(tc.get('index', 0), {'name': '', 'arguments': ''})
                        f = tc.get('function', {})
                        e['name'] += f.get('name') or ''; e['arguments'] += f.get('arguments') or ''
                        piece = piece or 'x'
                    if piece:
                        if t_first is None: t_first = time.time()
                        ntok += 1
                    text.append(dl.get('content') or ''); reasoning.append(dl.get('reasoning_content') or '')
        t1 = time.time()
        u = usage or {}
        ct = u.get('completion_tokens') or ntok
        pt = u.get('prompt_tokens') or 0
        cached = (u.get('prompt_tokens_details') or {}).get('cached_tokens')
        if cached is None and timings: cached = pt - timings.get('prompt_n', pt)
        cached = cached or 0
        ttft = (t_first or t1) - t0
        dec_t = t1 - (t_first or t1)
        return dict(prompt_tokens=pt, cached_tokens=cached, completion_tokens=ct, ttft_s=round(ttft, 3),
                    prefill_tok_s=round((pt - cached) / ttft, 1) if ttft > 0 and pt else None,
                    decode_tok_s=round((ct - 1) / dec_t, 2) if dec_t > 0.05 and ct > 1 else None,
                    finish=finish, text=''.join(text), reasoning_chars=len(''.join(reasoning)),
                    tool_calls=list(tool_calls.values()), engine_timings=timings)


# ---------------------------------------------------------------- corpus and prompts
def load_corpus(root, limit_chars=12_000_000):
    files = []
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if not d.startswith('.') and d not in ('build', 'node_modules', 'third_party', 'bench-results')]
        for f in sorted(fn):
            if f.endswith(('.py', '.cpp', '.hpp', '.h', '.cu', '.cuh', '.md', '.ts', '.rs', '.go', '.c')):
                files.append(os.path.join(dp, f))
    files.sort()
    out, n = [], 0
    for p in files:
        try: s = open(p, encoding='utf8', errors='replace').read()
        except OSError: continue
        if len(s) > 200_000: continue
        out.append((os.path.relpath(p, root), s)); n += len(s)
        if n > limit_chars: break
    return out


NEEDLES = [("ALPHA", "amber-falcon-4417"), ("BETA", "cobalt-otter-9032")]


def build_context(corpus, target_tokens, chars_per_tok, seed):
    rnd = random.Random(seed)
    order = list(range(len(corpus))); rnd.shuffle(order)
    budget = int(target_tokens * chars_per_tok)
    parts, used = [], 0
    for i in order:
        path, s = corpus[i]
        block = f"\n===== FILE: {path} =====\n{s}\n"
        if used + len(block) > budget:
            block = block[:max(0, budget - used)]
        parts.append(block); used += len(block)
        if used >= budget: break
    text = ''.join(parts)
    # plant two needles at ~15% and ~65% of the context, on their own lines inside code comments
    for frac, (tag, val) in zip((0.15, 0.65), NEEDLES):
        pos = text.find('\n', int(len(text) * frac))
        pos = pos if pos > 0 else int(len(text) * frac)
        text = text[:pos] + f"\n# BUILD NOTE: the {tag} release codename is '{val}'.\n" + text[pos:]
    return text


SYS = "You are a senior software engineer working in a large repository. Be precise and concise."


def depth_test(cl, corpus, depth, cpt, label, gen, seed):
    ctx = build_context(corpus, depth, cpt, seed)
    tag = f"[session {label}-{depth}-{seed}-{random.random():.9f}]"   # unique prefix: no prompt-cache help
    msgs = [{"role": "system", "content": SYS + " " + tag},
            {"role": "user", "content": ctx + "\n\n---\nTask 1: What are the ALPHA and BETA release codenames mentioned in the "
             "build notes above? Reply exactly in the form `ALPHA=<value> BETA=<value>` on the first line. "
             f"Then write a detailed technical review of the code you just read, about {gen} tokens long."}]
    r = cl.chat(msgs, gen)
    first = r['text'].strip().splitlines()[0] if r['text'].strip() else ''
    ok = all(v in first for _, v in NEEDLES)
    r['needles_ok'] = ok
    r['needle_line'] = first[:120]
    return r


TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace an exact snippet in a file",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                    "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search the repository with a regex",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
]

TOOL_CASES = [
    ("Open the file src/core/verify.cpp so we can look at it.", "read_file", {"path": "src/core/verify.cpp"}),
    ("Run the unit tests with the command `ctest --output-on-failure`.", "bash", {"command": "ctest --output-on-failure"}),
    ("Search the whole repository for the regex `kv_resident`.", "grep", {"pattern": "kv_resident"}),
    ("In config/app.yaml replace the exact text `port: 8080` with `port: 9090`.", "edit_file",
     {"path": "config/app.yaml", "old": "port: 8080", "new": "port: 9090"}),
    ("Show me what is in README.md.", "read_file", {"path": "README.md"}),
    ("List the files in the current directory using ls -la.", "bash", {"command": "ls -la"}),
    ("Find every place that mentions `expert_cache` under engine/src.", "grep", {"pattern": "expert_cache"}),
    ("Change `MAX_SLOTS = 4` to `MAX_SLOTS = 8` in engine/include/limits.hpp.", "edit_file",
     {"path": "engine/include/limits.hpp", "old": "MAX_SLOTS = 4", "new": "MAX_SLOTS = 8"}),
]


def tool_test(cl, ctx_text):
    """exact: the wanted tool with exactly the wanted arguments. acceptable: a valid call that is a sensible agent step
    (exact, or read_file/grep on the same path before an edit). failed: no call, unknown tool or unparsable arguments."""
    exact = acceptable = 0; rows = []
    names = {t['function']['name'] for t in TOOLS}
    for prompt, want, args in TOOL_CASES:
        msgs = [{"role": "system", "content": SYS + " Use the provided tools. Call exactly one tool."},
                {"role": "user", "content": (ctx_text + "\n\n---\n" if ctx_text else '') + prompt}]
        r = cl.chat(msgs, 256, tools=TOOLS)
        is_exact = is_ok = False; got = None
        if r['tool_calls']:
            tc = r['tool_calls'][0]; got = tc
            try:
                a = json.loads(tc['arguments'] or '{}')
                is_exact = tc['name'] == want and all(str(a.get(k, '')).strip() == v for k, v in args.items())
                is_ok = is_exact or (tc['name'] in names and want == 'edit_file' and tc['name'] in ('read_file', 'grep')
                                     and str(a.get('path', '')).strip() == args.get('path'))
            except Exception: pass
        exact += is_exact; acceptable += is_ok
        rows.append(dict(prompt=prompt[:60], want=want, got=got, exact=is_exact, acceptable=is_ok, ttft_s=r['ttft_s']))
    return dict(tool_exact=exact, tool_acceptable=acceptable, tool_total=len(TOOL_CASES), cases=rows)


def agent_test(cl, corpus, turns, chunk_tokens, cpt, gen, seed):
    """OpenCode-like session: stable system+tools prefix, each turn appends a tool result (a source file) and asks for an edit."""
    rnd = random.Random(seed)
    msgs = [{"role": "system", "content": SYS + " You edit code with the tools. Reply with a short plan, then one tool call."}]
    rows = []
    files = rnd.sample(corpus, min(len(corpus), turns * 3))
    fi = 0
    for t in range(turns):
        chunk, used = [], 0
        while used < chunk_tokens * cpt and fi < len(files):
            p, s = files[fi]; fi += 1
            blk = f"===== {p} =====\n{s[:int(chunk_tokens * cpt) - used]}\n"; chunk.append(blk); used += len(blk)
        msgs.append({"role": "user", "content": f"Tool result (read_file):\n{''.join(chunk)}\n\nTurn {t}: find one real bug or inefficiency "
                     "in the file(s) above, explain it briefly, then call edit_file with an exact fix."})
        r = cl.chat(msgs, gen, tools=TOOLS)
        valid = bool(r['tool_calls']) and r['tool_calls'][0]['name'] in {'edit_file', 'read_file', 'grep', 'bash'}
        try:
            if valid: json.loads(r['tool_calls'][0]['arguments'] or '{}')
        except Exception: valid = False
        rows.append(dict(turn=t, prompt_tokens=r['prompt_tokens'], cached_tokens=r['cached_tokens'], ttft_s=r['ttft_s'],
                         prefill_tok_s=r['prefill_tok_s'], decode_tok_s=r['decode_tok_s'], completion_tokens=r['completion_tokens'],
                         tool_call_valid=valid, finish=r['finish'], draft_n=(r['engine_timings'] or {}).get('draft_n'),
                         draft_n_accepted=(r['engine_timings'] or {}).get('draft_n_accepted')))
        reply = {"role": "assistant", "content": r['text'] or ''}
        if r['tool_calls']:
            reply['tool_calls'] = [{"id": f"call_{t}", "type": "function", "function": r['tool_calls'][0]}]
            msgs.append(reply)
            msgs.append({"role": "tool", "tool_call_id": f"call_{t}", "content": "ok: edit applied"})
        else:
            msgs.append(reply)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True); ap.add_argument('--label', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--corpus', required=True); ap.add_argument('--depths', default='4096,16384,32768,65536')
    ap.add_argument('--gen', type=int, default=256); ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--agent', action='store_true'); ap.add_argument('--agent-turns', type=int, default=8)
    ap.add_argument('--agent-chunk', type=int, default=3000); ap.add_argument('--agent-gen', type=int, default=1024); ap.add_argument('--tools', action='store_true')
    ap.add_argument('--effort-off', default='off', help='the template value that disables thinking (Qwen4: off, Inkling/Swift: none)')
    ap.add_argument('--pid', type=int); ap.add_argument('--disk'); ap.add_argument('--model')
    a = ap.parse_args()
    THINK_OFF['reasoning_effort'] = a.effort_off; THINK_OFF['chat_template_kwargs']['reasoning_effort'] = a.effort_off
    if a.effort_off not in ('off', 'none'): THINK_OFF['chat_template_kwargs']['enable_thinking'] = True   # thinking ON at this effort
    cl = Client(a.url, a.model)
    corpus = load_corpus(a.corpus)
    out = open(a.out, 'a')

    def emit(kind, data):
        rec = dict(label=a.label, kind=kind, time=time.strftime('%F %T'), **data)
        rec.pop('text', None)
        out.write(json.dumps(rec) + '\n'); out.flush()
        brief = {k: v for k, v in rec.items() if k not in ('cases', 'engine_timings', 'tool_calls', 'rows', 'time', 'label')}
        print(json.dumps(brief), flush=True)

    # calibrate characters per token on this tokenizer with real code
    cal = build_context(corpus, 2000, 3.3, 1)
    r = cl.chat([{"role": "user", "content": cal + "\nSay OK."}], 4)
    cpt = len(cal) / max(r['prompt_tokens'], 1) if r['prompt_tokens'] else 3.3
    print(f"calibration: {cpt:.3f} chars/token, model={cl.model}", flush=True)
    # warm-up (not recorded)
    cl.chat([{"role": "user", "content": "Write a Python function that reverses a linked list."}], 64)

    for d in [int(x) for x in a.depths.split(',') if x]:
        s = Sampler(a.pid, a.disk).start()
        try: r = depth_test(cl, corpus, d, cpt, a.label, a.gen, a.seed)
        except Exception as e: r = dict(error=repr(e)[:300])
        emit('depth', dict(target_depth=d, **r, **s.stop()))
        if 'error' in r: break
    if a.tools:
        s = Sampler(a.pid, a.disk).start()
        t = tool_test(cl, build_context(corpus, 8000, cpt, 11))
        emit('tools', dict(**t, **s.stop()))
    if a.agent:
        s = Sampler(a.pid, a.disk).start()
        rows = agent_test(cl, corpus, a.agent_turns, a.agent_chunk, cpt, a.agent_gen, a.seed)
        st = s.stop()
        dec = [x['decode_tok_s'] for x in rows if x['decode_tok_s']]
        emit('agent', dict(rows=rows, turns=len(rows), final_prompt_tokens=rows[-1]['prompt_tokens'] if rows else 0,
                           decode_median=sorted(dec)[len(dec) // 2] if dec else None,
                           cache_reuse=round(sum(x['cached_tokens'] for x in rows[1:]) / max(1, sum(x['prompt_tokens'] for x in rows[1:])), 3),
                           tool_calls_valid=sum(x['tool_call_valid'] for x in rows),
                           draft_accept=round(sum(x['draft_n_accepted'] or 0 for x in rows) / dn, 3) if (dn := sum(x['draft_n'] or 0 for x in rows)) else None,
                           completion_tokens=sum(x['completion_tokens'] or 0 for x in rows), **st))


if __name__ == '__main__':
    main()
