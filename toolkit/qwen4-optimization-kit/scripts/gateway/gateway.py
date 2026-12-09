#!/usr/bin/env python3
"""Optional lightweight OpenAI-compatible gateway in front of one or more Strata servers (standard library only).

  python gateway.py --config gateway.json          (example: scripts/gateway/gateway.example.json)

What it does
  * One stable endpoint for clients (default http://127.0.0.1:8080/v1) over several backends (one per GPU or mode).
  * Routing by the request's "model":
      - a backend's own model id (e.g. qwen4-gsq-gpu0)  -> exactly that backend (explicit GPU selection);
      - a pool alias (e.g. qwen4-gsq)                    -> session affinity: the same agent session always returns to the
        backend that holds its prompt cache; a NEW session goes to the least-loaded healthy backend of the pool.
    Session key: header X-Session-Id (or "x-opencode-session"), else the body's "user", else a hash of the model, the
    first system message and the first user message (stable for one agent conversation).
  * Per-backend concurrency limit (default 1: a Strata server decodes one request at a time unless it runs batch slots)
    with a bounded queue and timeout (503 + Retry-After when full). The gateway never claims concurrency the backend
    does not have: two requests to one single-slot backend wait in line.
  * Streaming pass-through; if the client disconnects, the upstream connection is closed so the server cancels the turn.
  * Auth: client keys (Bearer or x-api-key) from a file; admin key for /admin/*. Never logs prompts or keys.
  * Health: GET /health and /v1/models of each backend every 15 s; unhealthy backends get no new sessions.
  * Mode switching: POST /admin/mode {"mode": "dual-fast"} drains (new requests get 503), waits for running requests,
    runs `multi_serve.py switch <mode file>` (transactional, verifies GPU memory release, restores the old mode on
    failure) and activates that mode's backends.
Endpoints: GET /v1/models, POST /v1/chat/completions, /v1/messages, /v1/responses (proxied), GET /health,
GET /admin/status, POST /admin/mode.
"""
import argparse, hashlib, hmac, http.client, json, subprocess, sys, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROXIED = ('/v1/chat/completions', '/v1/messages', '/v1/responses')


def read_keys(path):
    if not path:
        return []
    return [l.strip() for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip() and not l.startswith('#')]


class Backend:
    def __init__(self, d):
        self.id, self.url, self.model_id = d['id'], d['url'].rstrip('/'), d['model_id']
        self.gpus = d.get('gpus', [])
        self.key = read_keys(d.get('api_key_file'))[:1]
        self.key = self.key[0] if self.key else ''
        self.max_concurrent = int(d.get('max_concurrent', 1))
        self.sem = threading.Semaphore(self.max_concurrent)
        self.active = 0; self.queued = 0; self.served = 0; self.errors = 0
        self.healthy = False; self.last_check = 0; self.note = 'not checked'
        self.lock = threading.Lock()

    def conn(self, timeout):
        u = urllib.parse.urlsplit(self.url)
        return http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)

    def check(self):
        try:
            c = self.conn(5)
            c.request('GET', '/health'); h = json.loads(c.getresponse().read() or b'{}')
            c.request('GET', '/v1/models', headers={'Authorization': 'Bearer ' + self.key} if self.key else {})
            r = c.getresponse(); m = json.loads(r.read() or b'{}')
            ids = [x.get('id') for x in m.get('data', [])]
            self.healthy = bool(h.get('loaded')) and r.status == 200
            self.note = 'ok' if self.healthy else f'health={h.get("status")} loaded={h.get("loaded")} models={ids}'
        except Exception as e:
            self.healthy, self.note = False, f'{type(e).__name__}: {e}'[:120]
        self.last_check = time.time()

    def load(self):
        return self.active + self.queued


class Gateway:
    def __init__(self, cfg):
        self.cfg = cfg
        self.backends = {b['id']: Backend(b) for b in cfg['backends']}
        self.pools = cfg.get('pools', {})
        self.modes = cfg.get('modes', {})
        self.mode = cfg.get('initial_mode')
        self.active_ids = set(self.modes.get(self.mode, {}).get('backends', self.backends)) if self.mode else set(self.backends)
        self.keys = read_keys(cfg.get('client_keys_file'))
        self.admin = read_keys(cfg.get('admin_keys_file'))
        self.affinity = {}            # session key -> (backend id, last used)
        self.ttl = float(cfg.get('session_ttl_s', 7200))
        self.queue_timeout = float(cfg.get('queue_timeout_s', 600))
        self.max_queue = int(cfg.get('max_queue_per_backend', 4))
        self.read_timeout = float(cfg.get('read_timeout_s', 1800))
        self.switching = False
        self.lock = threading.Lock()
        threading.Thread(target=self.health_loop, daemon=True).start()

    def health_loop(self):
        while True:
            for b in list(self.backends.values()):
                if b.id in self.active_ids:
                    b.check()
                else:
                    b.healthy, b.note = False, 'inactive in this mode'
            time.sleep(float(self.cfg.get('health_interval_s', 15)))

    def authorized(self, headers, admin=False):
        keys = self.admin if admin else (self.keys + self.admin)
        if not keys:
            return not admin and self.cfg.get('host', '127.0.0.1') in ('127.0.0.1', 'localhost', '::1')
        got = headers.get('x-api-key') or (headers.get('Authorization') or '').removeprefix('Bearer ').strip()
        return any(hmac.compare_digest(got.encode(), k.encode()) for k in keys)

    def session_key(self, headers, body):
        for h in ('X-Session-Id', 'x-opencode-session', 'x-session-affinity'):
            if headers.get(h):
                return 'h:' + headers[h]
        if body.get('user'):
            return 'u:' + str(body['user'])
        msgs = body.get('messages') or body.get('input') or []
        first_sys = next((json.dumps(m.get('content'))[:4000] for m in msgs if isinstance(m, dict) and m.get('role') in ('system', 'developer')), '')
        first_user = next((json.dumps(m.get('content'))[:4000] for m in msgs if isinstance(m, dict) and m.get('role') == 'user'), '')
        return 'p:' + hashlib.sha256((body.get('model', '') + first_sys + first_user).encode()).hexdigest()[:24]

    def pick(self, model, headers, body):
        """(backend, reason) or (None, error)."""
        for b in self.backends.values():
            if b.model_id == model:
                if b.id not in self.active_ids:
                    return None, f'{model} is not served in the current mode ({self.mode})'
                return b, 'explicit'
        pool = self.pools.get(model)
        if pool is None:
            return None, f'unknown model {model!r}; available: {sorted(self.model_ids())}'
        members = [self.backends[i] for i in pool if i in self.active_ids and self.backends[i].healthy]
        if not members:
            return None, f'no healthy backend for {model} in mode {self.mode}'
        key = self.session_key(headers, body)
        now = time.time()
        with self.lock:
            for k in [k for k, (_, t) in self.affinity.items() if now - t > self.ttl]:
                del self.affinity[k]
            if key in self.affinity:
                bid = self.affinity[key][0]
                if any(m.id == bid for m in members):
                    self.affinity[key] = (bid, now)
                    return self.backends[bid], 'affinity'
            counts = {m.id: sum(1 for v in self.affinity.values() if v[0] == m.id) for m in members}
            b = min(members, key=lambda m: (m.load(), counts[m.id]))
            self.affinity[key] = (b.id, now)
            return b, 'new-session'

    def model_ids(self):
        ids = [b.model_id for b in self.backends.values() if b.id in self.active_ids]
        return ids + [p for p, mem in self.pools.items() if any(i in self.active_ids for i in mem)]

    def switch_mode(self, name):
        if name not in self.modes:
            return 400, {'error': f'unknown mode {name}; configured: {sorted(self.modes)}'}
        self.switching = True
        try:
            t0 = time.time()
            while any(b.active for b in self.backends.values()) and time.time() - t0 < float(self.cfg.get('drain_timeout_s', 600)):
                time.sleep(1)
            if any(b.active for b in self.backends.values()):
                return 409, {'error': 'requests still running after the drain timeout; mode unchanged'}
            cmd = [sys.executable, str(HERE.parent / 'launch' / 'multi_serve.py'), 'switch', self.modes[name]['file']]
            if self.modes[name].get('api_key_file'):
                cmd += ['--api-key-file', self.modes[name]['api_key_file']]
            r = subprocess.run(cmd, capture_output=True, text=True)
            ok = r.returncode == 0
            if ok:
                self.mode, self.active_ids = name, set(self.modes[name]['backends'])
                with self.lock:
                    self.affinity.clear()
            for b in self.backends.values():
                b.check() if b.id in self.active_ids else None
            return (200 if ok else 500), {'mode': self.mode, 'switched': ok, 'log_tail': (r.stdout + r.stderr)[-2000:]}
        finally:
            self.switching = False


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    gw = None

    def log_message(self, fmt, *args):          # no prompts, no keys: method, path, status only
        sys.stderr.write(f'{time.strftime("%H:%M:%S")} {self.command} {self.path.split("?")[0]} {args[1] if len(args) > 1 else ""}\n')

    def send_json(self, code, obj, extra=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body)))
        for k, v in (extra or {}).items(): self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        g, path = self.gw, self.path.split('?')[0]
        if path == '/health':
            return self.send_json(200, {'status': 'ok', 'mode': g.mode, 'switching': g.switching,
                                        'healthy_backends': [b.id for b in g.backends.values() if b.healthy]})
        if path.startswith('/admin/'):
            if not g.authorized(self.headers, admin=True):
                return self.send_json(401, {'error': 'admin key required'})
            if path == '/admin/status':
                return self.send_json(200, {'mode': g.mode, 'switching': g.switching, 'sessions': len(g.affinity),
                    'backends': [dict(id=b.id, url=b.url, model_id=b.model_id, gpus=b.gpus, healthy=b.healthy, note=b.note,
                                      active=b.active, queued=b.queued, served=b.served, errors=b.errors,
                                      max_concurrent=b.max_concurrent, active_in_mode=b.id in g.active_ids)
                                 for b in g.backends.values()]})
        if not g.authorized(self.headers):
            return self.send_json(401, {'error': {'message': 'invalid or missing API key'}})
        if path in ('/v1/models', '/models'):
            return self.send_json(200, {'object': 'list', 'data': [{'id': i, 'object': 'model', 'owned_by': 'local'} for i in g.model_ids()]})
        self.send_json(404, {'error': {'message': f'not found: {path}'}})

    def do_POST(self):
        g, path = self.gw, self.path.split('?')[0]
        n = int(self.headers.get('Content-Length') or 0)
        raw = self.rfile.read(n) if n else b''
        if path == '/admin/mode':
            if not g.authorized(self.headers, admin=True):
                return self.send_json(401, {'error': 'admin key required'})
            code, obj = g.switch_mode((json.loads(raw or b'{}')).get('mode'))
            return self.send_json(code, obj)
        if not g.authorized(self.headers):
            return self.send_json(401, {'error': {'message': 'invalid or missing API key'}})
        if path not in PROXIED:
            return self.send_json(404, {'error': {'message': f'not proxied: {path}'}})
        if g.switching:
            return self.send_json(503, {'error': {'message': 'switching operating mode; retry shortly'}}, {'Retry-After': '30'})
        try:
            body = json.loads(raw or b'{}')
        except ValueError:
            return self.send_json(400, {'error': {'message': 'invalid JSON'}})
        b, why = g.pick(body.get('model', ''), self.headers, body)
        if b is None:
            return self.send_json(404 if why.startswith('unknown') else 503, {'error': {'message': why}})
        if b.queued >= g.max_queue:
            return self.send_json(503, {'error': {'message': f'{b.id} queue full'}}, {'Retry-After': '10'})
        with b.lock: b.queued += 1
        got = b.sem.acquire(timeout=g.queue_timeout)
        with b.lock: b.queued -= 1
        if not got:
            return self.send_json(503, {'error': {'message': f'{b.id}: waited {g.queue_timeout:.0f} s for a free slot'}}, {'Retry-After': '30'})
        with b.lock: b.active += 1
        try:
            self.forward(b, path, body)
        finally:
            with b.lock: b.active -= 1
            b.sem.release()

    def forward(self, b, path, body):
        body['model'] = b.model_id                     # the backend's own id, whatever alias the client used
        data = json.dumps(body).encode()
        hdr = {'Content-Type': 'application/json', 'Content-Length': str(len(data))}
        if b.key: hdr['Authorization'] = 'Bearer ' + b.key
        c = b.conn(self.gw.read_timeout)
        try:
            c.request('POST', path, body=data, headers=hdr)
            r = c.getresponse()
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in ('transfer-encoding', 'connection', 'content-length'):
                    self.send_header(k, v)
            self.send_header('X-Gateway-Backend', b.id)
            self.send_header('Transfer-Encoding', 'chunked'); self.end_headers()
            while True:
                chunk = r.read1(65536) if hasattr(r, 'read1') else r.read(65536)
                if not chunk:
                    break
                self.wfile.write(f'{len(chunk):X}\r\n'.encode() + chunk + b'\r\n'); self.wfile.flush()
            self.wfile.write(b'0\r\n\r\n'); self.wfile.flush()
            b.served += 1
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            b.errors += 1                                # client went away: closing upstream cancels the turn
        except Exception as e:
            b.errors += 1
            try:
                self.send_json(502, {'error': {'message': f'backend {b.id}: {type(e).__name__}'}})
            except Exception:
                pass
        finally:
            c.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding='utf-8'))
    host, port = cfg.get('host', '127.0.0.1'), int(cfg.get('port', 8080))
    if host not in ('127.0.0.1', 'localhost', '::1') and not read_keys(cfg.get('client_keys_file')):
        raise SystemExit(f'host {host} is reachable from other machines: set client_keys_file (see guides/remote-access.md)')
    Handler.gw = Gateway(cfg)
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    print(f'gateway on http://{host}:{port}/v1  mode={Handler.gw.mode}  backends={list(Handler.gw.backends)}  pools={list(Handler.gw.pools)}', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
