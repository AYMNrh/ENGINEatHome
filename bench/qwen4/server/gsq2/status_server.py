"""Local status site for the 2026-12-09 server GSQ-RCO investigation (pattern of ../mtp1207/status_server.py).

Every 15 s: the campaign steps (F:/q4lab/gsq2/status.json), the server's GPU / gateway / power cap / disk / runner progress and
per-run results (q4bench, correctness, runtime KLD, load lines) over SSH, and the desktop's SWE-bench rows.
usage: python status_server.py [port]   ->  http://127.0.0.1:8766
"""
import json, os, re, shutil, subprocess, sys, threading, time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY = os.environ.get('HOMELAB_SSH_KEY', '')                 # path of the SSH key for the server
HOST = os.environ.get('HOMELAB_SSH', 'user@server')          # user@host of the server
STATUS = Path('F:/q4lab/gsq2/status.json')
AGENT = Path('F:/q4lab/agent-eval/results.jsonl')
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
SEP = '@@@SEP@@@'
REMOTE = ('G=~/llm/q4lab/gsq2; nvidia-smi --query-gpu=memory.used,memory.total,power.draw,power.limit,utilization.gpu --format=csv,noheader,nounits; '
          f'echo {SEP}; systemctl is-active engineathome-api; echo {SEP}; df -B1 ~ | tail -1; echo {SEP}; tail -40 $G/progress.txt 2>/dev/null; '
          f'echo {SEP}; cat $G/results/q4bench.jsonl 2>/dev/null; echo {SEP}; cat $G/results/correct.jsonl 2>/dev/null; echo {SEP}; '
          f'cat $G/results/runtime_kld.jsonl 2>/dev/null | cut -c1-600; echo {SEP}; '
          'for f in $G/logs/P*.out $G/logs/S*.out; do [ -f "$f" ] && echo "FILE $(basename $f .out)" && grep -a -E "^ready=|^PEAK|expert cache [0-9]|KV streaming|LOAD_FAILED|MEMGUARD|HOLD_|SYS " "$f" | cut -c1-260; done')
state = {'error': 'connecting...'}


def num(x):
    try: return float(x)
    except Exception: return None


def poll():
    while True:
        st = {}
        try: st['campaign'] = json.loads(STATUS.read_text())
        except Exception: st['campaign'] = {}
        try:
            out = subprocess.run(['ssh', '-i', KEY, '-o', 'IdentitiesOnly=yes', '-o', 'ConnectTimeout=10', HOST, REMOTE],
                                 capture_output=True, text=True, timeout=60).stdout.split(SEP)
            gpu = [num(x) for x in out[0].strip().split(',')]
            st['gpu'] = dict(zip(('mem_mib', 'mem_total', 'power_w', 'power_limit', 'util'), gpu))
            st['gateway'] = out[1].strip()
            d = out[2].split(); st['server_disk_free_gb'] = round(int(d[3]) / 1e9, 1) if len(d) > 3 else None
            prog = [l for l in out[3].strip().splitlines() if l]
            st['progress'] = prog[-12:]
            running = {}
            for l in prog:
                p = l.split()
                if p[0] == 'START': running[p[1]] = int(p[2])
                elif p[0] == 'END': running.pop(p[1], None)
            st['running'] = [dict(name=k, minutes=round((time.time() - v) / 60, 1)) for k, v in running.items()]
            rows = defaultdict(list)
            for l in out[4].splitlines():
                try: r = json.loads(l)
                except Exception: continue
                if r.get('kind') != 'depth': continue
                t = r.get('engine_timings') or {}
                acc, dn, ct = t.get('draft_n_accepted') or 0, t.get('draft_n') or 0, r.get('completion_tokens') or 0
                rows[r['label']].append(dict(depth=r['prompt_tokens'], decode=r['decode_tok_s'], prefill=r['prefill_tok_s'], ttft=r['ttft_s'],
                    accept=round(acc / dn, 2) if dn else None, tps=round(ct / (ct - acc), 2) if dn and ct > acc else None,
                    vram=r.get('vram_peak_mib'), rss=r.get('rss_peak_gib'), power=r.get('power_mean_w'), pcie_rx=r.get('pcie_rx_mean_mbs'),
                    disk=r.get('disk_read_mib'), needles=r.get('needles_ok')))
            st['perf'] = rows
            corr = {}
            for l in out[5].splitlines():
                try: r = json.loads(l)
                except Exception: continue
                q = r.get('qeval') or {}
                corr[r['label']] = dict(fence=r.get('fence_answers'), code=r.get('fence_code_pass'), multi=r.get('multi_ok'), result=r.get('result_ok'),
                                        stream=r.get('stream_identical'), parser=r.get('parser_failures'), gate=r.get('gate_pass'),
                                        tools=f"{q.get('tool_pass')}/{q.get('tool_total')}" if q else None)
            st['correct'] = corr
            kld = []
            for l in out[6].splitlines():
                m = re.search(r'"label": "([^"]+)".*?"mean_kld": ([0-9.]+).*?"same_top": ([0-9.]+)', l)
                if m: kld.append(dict(label=m.group(1), kld=float(m.group(2)), top1=float(m.group(3))))
            st['kld'] = kld
            runs, cur = {}, None
            for l in out[7].splitlines():
                if l.startswith('FILE '): cur = l[5:]; runs[cur] = []
                elif cur: runs[cur].append(l)
            st['runs'] = runs
            st['error'] = None
        except Exception as e:
            st['error'] = str(e)[:200]
        try:
            sw = defaultdict(list)
            for l in AGENT.read_text(encoding='utf-8').splitlines():
                r = json.loads(l)
                if r['label'].startswith('srv-'):
                    sw[r['label']].append(dict(task=r['task'], strict=r['strict_passed'], s=r['agent_seconds'], calls=r['tool_calls'],
                                               err=r['tool_errors'], tokens=r['completion_tokens']))
            st['swe'] = sw
        except Exception:
            st['swe'] = {}
        st['desktop_c_free_gb'] = round(shutil.disk_usage('C:/').free / 1e9, 1)
        st['fetched'] = time.strftime('%H:%M:%S')
        state.clear(); state.update(st)
        time.sleep(15)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        if self.path.startswith('/api'):
            body, ctype = json.dumps(state).encode(), 'application/json'
        else:
            body, ctype = (HERE / 'status.html').read_bytes(), 'text/html; charset=utf-8'
        self.send_response(200); self.send_header('Content-Type', ctype); self.send_header('Cache-Control', 'no-store')
        self.end_headers(); self.wfile.write(body)


threading.Thread(target=poll, daemon=True).start()
print(f'http://127.0.0.1:{PORT}')
ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()
