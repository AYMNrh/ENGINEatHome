"""Parallel ranged HTTP download with resume-by-chunk and SHA256 check (stdlib only).
usage: python3 pdl.py URL OUT SIZE SHA256 [connections]
Resumes from OUT.chunks; every 64 MiB chunk has a 300 s deadline and 8 retries; exit 0 only on a SHA256 match.
Optional: HF_TOKEN in the environment adds an Authorization header (gated repositories only)."""
import hashlib, os, queue, sys, threading, time, urllib.request

url, out, size, want = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].strip().lower()
conns = int(sys.argv[5]) if len(sys.argv) > 5 else 8
CHUNK = 64 * 2 ** 20
done_path = out + '.chunks'
done = set()
if os.path.exists(done_path):
    done = {int(x) for x in open(done_path).read().split()}
if not os.path.exists(out): open(out, "wb").close()
fd = None
if os.path.getsize(out) != size:
    with open(out, 'r+b') as f: f.truncate(size)
q = queue.Queue()
for start in range(0, size, CHUNK):
    if start not in done:
        q.put(start)
lock = threading.Lock()
log = open(done_path, 'a')
got = [0]
errors = []


def worker():
    fh = open(out, 'r+b')
    while True:
        try:
            start = q.get_nowait()
        except queue.Empty:
            fh.close(); return
        end = min(start + CHUNK, size) - 1
        for attempt in range(8):
            try:
                hdr = {'Range': f'bytes={start}-{end}', 'User-Agent': 'pdl/1.0'}
                if os.environ.get('HF_TOKEN'): hdr['Authorization'] = 'Bearer ' + os.environ['HF_TOKEN']
                req = urllib.request.Request(url, headers=hdr)
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status != 206:
                        raise RuntimeError(f'expected 206, got {r.status}')
                    buf, deadline = [], time.time() + 300   # a trickling connection must not hold a chunk forever
                    while True:
                        piece = r.read(2 ** 20)
                        if not piece: break
                        buf.append(piece)
                        if time.time() > deadline: raise RuntimeError('chunk slower than 300 s')
                    data = b''.join(buf)
                if len(data) != end - start + 1:
                    raise RuntimeError('short read')
                fh.seek(start); fh.write(data)
                with lock:
                    log.write(f'{start}\n'); log.flush()
                    got[0] += len(data)
                break
            except Exception as exc:
                time.sleep(2 + attempt * 3)
                if attempt == 7:
                    errors.append((start, repr(exc)))


threads = [threading.Thread(target=worker, daemon=True) for _ in range(conns)]
t0 = time.time()
for t in threads:
    t.start()
while any(t.is_alive() for t in threads):
    time.sleep(15)
    rate = got[0] / max(time.time() - t0, 1) / 1e6
    print(f'{time.strftime("%H:%M:%S")} +{got[0] / 1e9:.2f} GB this run, {rate:.1f} MB/s, chunks left ~{q.qsize()}', flush=True)
log.close()
if errors:
    print('FAILED chunks:', errors[:5]); sys.exit(1)
h = hashlib.sha256()
with open(out, 'rb') as f:
    for block in iter(lambda: f.read(16 * 2 ** 20), b''):
        h.update(block)
ok = h.hexdigest() == want
print('sha256', h.hexdigest(), 'OK' if ok else 'MISMATCH (want ' + want + ')', flush=True)
if ok:
    try: os.remove(done_path)
    except OSError: pass
sys.exit(0 if ok else 2)
