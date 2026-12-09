#!/usr/bin/env python3
"""Optional on-demand status page for one or two GPUs and their Strata backends (standard library + nvidia-smi).

  python status_page.py [--port 8770] [--backend gpu0=http://127.0.0.1:8097 --backend gpu1=http://127.0.0.1:8098]
                        [--gateway http://127.0.0.1:8080 --admin-key-file KEY] [--api-key-file KEY] [--idle-exit-min 30]
  then open http://127.0.0.1:8770   (JSON: /api)

Shows per GPU: utilization, VRAM, temperature, power / limit, PCIe link; host: available RAM, Windows commit or Linux
swap, CPU load, disk read/write rate; per backend: health, state (idle / reading / generating), queue, decode tok/s,
prompt-cache reuse, the last request's numbers, MTP acceptance when the engine reports it; the gateway's routing state.
No background polling: data is collected only when the page (or /api) is requested; the page refreshes itself every
5 s while it is open. The process exits after --idle-exit-min minutes without a request, so it cannot run forever.
Binds to 127.0.0.1 only. Without --backend it reads the ports of the running mode from multi_serve's state file.
"""
import argparse, ctypes, json, os, subprocess, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WIN = os.name == 'nt'
KIT = Path(__file__).resolve().parents[2]
LAST = {'t': time.time()}
PREV = {}


def sh(cmd, timeout=15):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ''


def gpus():
    q = 'index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,pcie.link.gen.current,pcie.link.width.current,display_active'
    rows = []
    for l in sh(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader,nounits']).strip().splitlines():
        v = [x.strip() for x in l.split(',')]
        if len(v) >= 11:
            rows.append(dict(zip(('index', 'name', 'util_pct', 'mem_used_mib', 'mem_total_mib', 'temp_c', 'power_w', 'power_limit_w',
                                  'pcie_gen', 'pcie_width', 'display'), v)))
    return rows


def host():
    out = {}
    if WIN:
        class MS(ctypes.Structure):
            _fields_ = [('l', ctypes.c_ulong), ('load', ctypes.c_ulong), ('tp', ctypes.c_ulonglong), ('ap', ctypes.c_ulonglong),
                        ('tpf', ctypes.c_ulonglong), ('apf', ctypes.c_ulonglong), ('tv', ctypes.c_ulonglong), ('av', ctypes.c_ulonglong), ('x', ctypes.c_ulonglong)]
        m = MS(); m.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        G = 2 ** 30
        out.update(ram_avail_gib=round(m.ap / G, 1), ram_total_gib=round(m.tp / G, 1), commit_used_gib=round((m.tpf - m.apf) / G, 1),
                   commit_limit_gib=round(m.tpf / G, 1))
        c = sh(['powershell', '-NoProfile', '-Command',
                "(Get-Counter '\\Processor(_Total)\\% Processor Time','\\PhysicalDisk(_Total)\\Disk Read Bytes/sec','\\PhysicalDisk(_Total)\\Disk Write Bytes/sec').CounterSamples.CookedValue"]).split()
        if len(c) >= 3:
            out.update(cpu_pct=round(float(c[0]), 1), disk_read_mbs=round(float(c[1]) / 1e6, 1), disk_write_mbs=round(float(c[2]) / 1e6, 1))
        return out
    mi = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
    out.update(ram_avail_gib=round(mi['MemAvailable'] / 2 ** 20, 1), ram_total_gib=round(mi['MemTotal'] / 2 ** 20, 1),
               swap_used_gib=round((mi['SwapTotal'] - mi['SwapFree']) / 2 ** 20, 2))
    cpu = [int(x) for x in open('/proc/stat').readline().split()[1:]]
    disk = [0, 0]
    for l in open('/proc/diskstats'):
        p = l.split()
        if p[2].startswith(('sd', 'nvme', 'vd')) and not p[2][-1].isdigit() or p[2].startswith('nvme') and 'p' not in p[2][4:]:
            disk[0] += int(p[5]); disk[1] += int(p[9])
    now = time.time()
    if 'cpu' in PREV:
        dt = now - PREV['t']
        busy = (sum(cpu) - cpu[3] - cpu[4]) - (sum(PREV['cpu']) - PREV['cpu'][3] - PREV['cpu'][4])
        tot = sum(cpu) - sum(PREV['cpu'])
        out.update(cpu_pct=round(100 * busy / max(tot, 1), 1), disk_read_mbs=round((disk[0] - PREV['disk'][0]) * 512 / dt / 1e6, 1),
                   disk_write_mbs=round((disk[1] - PREV['disk'][1]) * 512 / dt / 1e6, 1))
    PREV.update(cpu=cpu, disk=disk, t=now)
    return out


def get(url, key='', timeout=4):
    try:
        req = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + key} if key else {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        return {'_error': f'{type(e).__name__}'}


def backend(name, url, key):
    h = get(url + '/health')
    m = get(url + '/metrics', key)
    live = m.get('live') or {}
    last = (m.get('requests') or [{}])[0] if isinstance(m.get('requests'), list) and m.get('requests') else {}
    pick = {k: v for k, v in last.items() if any(s in k for s in ('tok_s', 'prompt', 'cached', 'reused', 'draft', 'accept', 'ttft', 'tokens'))
            and not isinstance(v, (dict, list))}
    return dict(name=name, url=url, health=h.get('status', h.get('_error')), loaded=h.get('loaded'), model=h.get('model'),
                max_context=h.get('max_context'), state=live.get('state'), queued=live.get('queued'), tok_s=live.get('tok_s'),
                prefill_tok_s=live.get('prefill_tok_s_mean'), prompt_reused=live.get('reused'), parallel=live.get('parallel'),
                last_request=pick, conversation_cache=m.get('conversation_cache') if isinstance(m.get('conversation_cache'), dict) else None)


def snapshot(a):
    bks = list(a.backend)
    if not bks:
        try:
            st = json.loads((Path(os.environ.get('LOG_DIR', KIT / 'logs')) / 'multi-mode.json').read_text())
            bks = [f'port{p}=http://127.0.0.1:{p}' for p in st.get('ports', [])]
        except Exception:
            pass
    key = (([l.strip() for l in open(a.api_key_file).read().splitlines() if l.strip()] or [''])[0]) if a.api_key_file else ''
    data = dict(time=time.strftime('%H:%M:%S'), gpus=gpus(), host=host(),
                backends=[backend(*b.split('=', 1), key) for b in bks])
    if a.gateway:
        ak = (([l.strip() for l in open(a.admin_key_file).read().splitlines() if l.strip()] or [''])[0]) if a.admin_key_file else ''
        data['gateway'] = get(a.gateway + '/admin/status', ak)
    return data


PAGE = """<!doctype html><meta charset=utf-8><title>Qwen4 status</title><meta name=viewport content="width=device-width">
<style>body{font:14px system-ui;margin:16px;background:#111;color:#ddd}table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #444;padding:4px 8px}
th{background:#222}h2{font-size:16px;margin:16px 0 4px}.bad{color:#f66}.ok{color:#6c6}pre{white-space:pre-wrap}</style>
<h1>Qwen4 local inference</h1><div id=t></div><div id=c></div>
<script>
function tbl(rows,cols){if(!rows||!rows.length)return '<i>none</i>';return '<table><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr>'+
rows.map(r=>'<tr>'+cols.map(c=>'<td>'+(typeof r[c]==='object'&&r[c]!==null?JSON.stringify(r[c]):(r[c]??''))+'</td>').join('')+'</tr>').join('')+'</table>'}
async function tick(){try{const d=await (await fetch('/api')).json();document.getElementById('t').textContent='updated '+d.time;
let h='<h2>GPUs</h2>'+tbl(d.gpus,['index','name','display','util_pct','mem_used_mib','mem_total_mib','temp_c','power_w','power_limit_w','pcie_gen','pcie_width'])+
'<h2>Host</h2>'+tbl([d.host],Object.keys(d.host))+'<h2>Backends</h2>'+tbl(d.backends,['name','url','health','loaded','model','max_context','state','queued','tok_s','prefill_tok_s','prompt_reused','parallel','last_request']);
if(d.gateway)h+='<h2>Gateway</h2><pre>'+JSON.stringify(d.gateway,null,1)+'</pre>';document.getElementById('c').innerHTML=h}catch(e){document.getElementById('t').textContent='error '+e}}
tick();setInterval(tick,5000)</script>"""


class H(BaseHTTPRequestHandler):
    a = None

    def log_message(self, *x):
        pass

    def do_GET(self):
        LAST['t'] = time.time()
        if self.path.startswith('/api'):
            body, ct = json.dumps(snapshot(self.a)).encode(), 'application/json'
        else:
            body, ct = PAGE.encode(), 'text/html; charset=utf-8'
        self.send_response(200); self.send_header('Content-Type', ct); self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(body)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8770)
    ap.add_argument('--backend', action='append', default=[], metavar='NAME=URL')
    ap.add_argument('--api-key-file'); ap.add_argument('--gateway'); ap.add_argument('--admin-key-file')
    ap.add_argument('--idle-exit-min', type=float, default=30)
    ap.add_argument('--once', action='store_true', help='print one JSON snapshot and exit')
    a = ap.parse_args()
    if a.once:
        print(json.dumps(snapshot(a), indent=1)); return
    H.a = a
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), H)
    def reaper():
        while time.time() - LAST['t'] < a.idle_exit_min * 60:
            time.sleep(10)
        print('no page views: exiting'); srv.shutdown()
    threading.Thread(target=reaper, daemon=True).start()
    print(f'status page: http://127.0.0.1:{a.port}  (exits after {a.idle_exit_min:g} idle minutes)', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
