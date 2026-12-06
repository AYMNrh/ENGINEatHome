"""Build a mixed-precision GGUF shard 1 by streaming two GGUFs (HTTP range or local) and writing one local file.

  python mix_gguf.py --base URL_OR_PATH --donor URL_OR_PATH --out OUT.gguf --take REGEX [--skip REGEX] [--dry]

Every tensor whose name matches --take (and not --skip) is copied from the donor (its type and bytes), everything else
from the base. The KV section (metadata, split.* keys) is the base's, byte for byte; tensor infos are rewritten with the
new types and offsets. Shapes must match. stdlib only; resumable is not needed (the output is rewritten from scratch).
"""
import argparse, hashlib, json, re, struct, time, urllib.request
from pathlib import Path

GT = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
      10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
      16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
      23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2)}
TN = {0: 'F32', 1: 'F16', 8: 'Q8_0', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 30: 'BF16', 20: 'IQ4_NL', 7: 'Q5_1'}


class Src:
    def __init__(self, loc):
        self.loc = loc
        self.is_local = not loc.startswith(('http://', 'https://'))

    def read(self, off, n):
        if self.is_local:
            with open(self.loc, 'rb') as g:
                g.seek(off); return g.read(n)
        for attempt in range(10):
            try:
                req = urllib.request.Request(self.loc, headers={'Range': f'bytes={off}-{off + n - 1}', 'User-Agent': 'mix/1.0'})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206 or not r.headers.get('Content-Range', '').startswith(f'bytes {off}-{off+n-1}/'):
                        raise ValueError(f'Unexpected HTTP range for bytes {off}-{off+n-1}')
                    b = r.read()
                if len(b) == n: return b
            except Exception as e:
                print(f'  retry {attempt} at {off}: {e}', flush=True); time.sleep(3 + 3 * attempt)
        raise RuntimeError(f'range read failed at {off}')


def parse(src):
    buf = bytearray(src.read(0, 16 << 20)); pos = [0]

    def need(n):
        while len(buf) < pos[0] + n:
            data = src.read(len(buf), max(16 << 20, n))
            if not data:
                raise ValueError('Truncated GGUF metadata')
            buf.extend(data)

    def u(fmt):
        n = struct.calcsize(fmt); need(n); v = struct.unpack_from('<' + fmt, buf, pos[0]); pos[0] += n; return v[0]

    def s():
        n = u('Q'); need(n); v = bytes(buf[pos[0]:pos[0] + n]).decode('utf-8', 'replace'); pos[0] += n; return v

    def val(t):
        if t in (0, 1): return u('B' if t == 0 else 'b')
        if t in (2, 3): return u('H' if t == 2 else 'h')
        if t in (4, 5): return u('I' if t == 4 else 'i')
        if t == 6: return u('f')
        if t == 7: return u('?')
        if t == 8: return s()
        if t == 9:
            at = u('I'); n = u('Q'); return [val(at) for _ in range(n)]
        if t in (10, 11): return u('Q' if t == 10 else 'q')
        if t == 12: return u('d')
        raise ValueError(t)

    assert bytes(buf[:4]) == b'GGUF'; pos[0] = 4
    ver = u('I'); nt = u('Q'); nkv = u('Q'); kv_start = pos[0]; meta = {}
    for _ in range(nkv):
        k = s(); t = u('I'); meta[k] = val(t)
    kv_end = pos[0]; kv_raw = bytes(buf[kv_start:kv_end]); tensors = []
    for _ in range(nt):
        name = s(); nd = u('I'); dims = [u('Q') for _ in range(nd)]; t = u('I'); off = u('Q')
        tensors.append(dict(name=name, dims=dims, type=t, off=off))
    align = int(meta.get('general.alignment', 32)); data_start = (pos[0] + align - 1) // align * align
    for x in tensors:
        ne = 1
        for d in x['dims']: ne *= d
        be, bb = GT[x['type']]; x['nbytes'] = ne // be * bb; x['abs'] = data_start + x['off']
    return dict(ver=ver, nkv=nkv, kv_raw=kv_raw, tensors=tensors, align=align, meta=meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True); ap.add_argument('--donor', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--take', required=True); ap.add_argument('--skip', default=r'^$'); ap.add_argument('--dry', action='store_true')
    ap.add_argument('--manifest', type=Path, help='Write a SHA256 provenance record for each replaced tensor')
    ap.add_argument('--expected-replacements', type=int)
    a = ap.parse_args()
    bs, ds = Src(a.base), Src(a.donor)
    B, D = parse(bs), parse(ds)
    dmap = {t['name']: t for t in D['tensors']}
    take, skip = re.compile(a.take), re.compile(a.skip)
    plan = []; moved = 0; delta = 0
    for t in B['tensors']:
        src, tt = ('base', t)
        if take.search(t['name']) and not skip.search(t['name']):
            d = dmap.get(t['name'])
            if d is None: raise SystemExit(f'donor lacks {t["name"]}')
            if d['dims'] != t['dims']: raise SystemExit(f'shape mismatch {t["name"]}: {t["dims"]} vs {d["dims"]}')
            if d['type'] != t['type']:
                src, tt = ('donor', d); moved += 1; delta += d['nbytes'] - t['nbytes']
        plan.append((src, t['name'], tt))
    print(f'{len(plan)} tensors, {moved} taken from the donor, size change {delta / 2**30:+.2f} GiB')
    if a.expected_replacements is not None and moved != a.expected_replacements:
        raise ValueError(f'Expected {a.expected_replacements} replacements, saw {moved}')
    by = {}
    for src, name, tt in plan:
        if src == 'donor':
            k = (TN.get(dmap[name]['type'], dmap[name]['type']), TN.get(next(t for t in B['tensors'] if t['name'] == name)['type'], '?'))
            by[k] = by.get(k, 0) + 1
    print('changes (donor type <- base type): count', by)
    if a.dry: return
    al = B['align']
    hdr = bytearray(b'GGUF' + struct.pack('<IQQ', B['ver'], len(plan), B['nkv']) + B['kv_raw'])
    off = 0; offs = []
    for src, name, tt in plan:
        nb = name.encode(); hdr += struct.pack('<Q', len(nb)) + nb + struct.pack('<I', len(tt['dims']))
        hdr += b''.join(struct.pack('<Q', d) for d in tt['dims']) + struct.pack('<IQ', tt['type'], off)
        offs.append(off); off += (tt['nbytes'] + al - 1) // al * al
    hdr += b'\0' * ((-len(hdr)) % al)
    t0 = time.time(); done = 0; total = off
    # pieces in output order: (source, absolute offset, length, padding after); 12 parallel range reads, written in order
    CH = 32 << 20; pieces = []
    hashes = {name: hashlib.sha256() for src, name, _ in plan if src == 'donor'}
    for (src, name, tt), o in zip(plan, offs):
        s = bs if src == 'base' else ds; p = 0
        while p < tt['nbytes']:
            n = min(CH, tt['nbytes'] - p); pieces.append([s, tt['abs'] + p, n, 0, name]); p += n
        pieces[-1][3] = (-tt['nbytes']) % al
    from concurrent.futures import ThreadPoolExecutor
    last = 0
    with open(a.out, 'xb') as f, ThreadPoolExecutor(12) as ex:
        f.write(hdr)
        futs = [ex.submit(p[0].read, p[1], p[2]) for p in pieces[:24]]; nxt = len(futs)
        for i, (s, o, n, pad, name) in enumerate(pieces):
            b = futs[i].result(); futs[i] = None
            if len(b) != n:
                raise ValueError(f'Short read for {name}')
            if name in hashes:
                hashes[name].update(b)
            if nxt < len(pieces):
                q = pieces[nxt]; futs.append(ex.submit(q[0].read, q[1], q[2])); nxt += 1
            f.write(b); f.write(b'\0' * pad); done += n
            if done - last >= (1 << 30):
                last = done; print(f'{done / 2**30:.1f} / {total / 2**30:.1f} GiB, {done / 2**20 / (time.time() - t0):.0f} MiB/s', flush=True)
    print(f'wrote {a.out}: {(len(hdr) + total) / 2**30:.2f} GiB in {time.time() - t0:.0f} s')
    if a.manifest:
        with a.manifest.open('x', encoding='utf-8') as manifest:
            json.dump([dict(tensor=name, type=entry['type'], shape=entry['dims'], bytes=entry['nbytes'],
                            donor_file_offset=entry['abs'], sha256=hashes[name].hexdigest())
                       for src, name, entry in plan if src == 'donor'], manifest, indent=2)
            manifest.write('\n')


if __name__ == '__main__':
    main()
