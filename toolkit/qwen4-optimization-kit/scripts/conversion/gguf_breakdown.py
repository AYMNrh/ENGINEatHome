"""Exact per-category byte breakdown of a GGUF from its header only (HTTP range or local file). stdlib only.
usage: python gguf_breakdown.py <url-or-path> [more ...]"""
import struct, sys, urllib.request, re, json
from collections import defaultdict

# ggml type -> (block elements, block bytes)
GT = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
      10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
      16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
      23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2),
      34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36)}
TN = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K',
      12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S',
      20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64',
      29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0', 39: 'MXFP4', 40: 'NVFP4'}


class Src:
    def __init__(self, loc):
        self.loc, self.buf, self.pos = loc, b'', 0
        self.f = None if loc.startswith('http') else open(loc, 'rb')

    def need(self, n):
        while len(self.buf) < self.pos + n:
            start, want = len(self.buf), max(8 << 20, self.pos + n - len(self.buf))
            if self.f:
                self.f.seek(start); chunk = self.f.read(want)
            else:
                req = urllib.request.Request(self.loc, headers={'Range': f'bytes={start}-{start + want - 1}'})
                chunk = urllib.request.urlopen(req, timeout=60).read()
            if not chunk: raise EOFError
            self.buf += chunk

    def rd(self, fmt):
        n = struct.calcsize('<' + fmt); self.need(n)
        v = struct.unpack_from('<' + fmt, self.buf, self.pos); self.pos += n
        return v[0] if len(v) == 1 else v

    def s(self):
        n = self.rd('Q'); self.need(n); v = self.buf[self.pos:self.pos + n].decode('utf8', 'replace'); self.pos += n; return v


def val(src, t):
    if t in (0, 1): return src.rd('B' if t == 0 else 'b')
    if t in (2, 3): return src.rd('H' if t == 2 else 'h')
    if t in (4, 5): return src.rd('I' if t == 4 else 'i')
    if t == 6: return src.rd('f')
    if t == 7: return bool(src.rd('B'))
    if t == 8: return src.s()
    if t == 9:
        it, n = src.rd('I'), src.rd('Q')
        if it in (0, 1, 7): src.need(n); src.pos += n; return f'<arr {n}>'
        if it in (2, 3): src.need(2 * n); src.pos += 2 * n; return f'<arr {n}>'
        if it in (4, 5, 6): src.need(4 * n); src.pos += 4 * n; return f'<arr {n}>'
        if it in (10, 11, 12): src.need(8 * n); src.pos += 8 * n; return f'<arr {n}>'
        return [val(src, it) for _ in range(n)] if n < 64 else (([val(src, it) for _ in range(n)]) and f'<arr {n}>')
    if t in (10, 11): return src.rd('Q' if t == 10 else 'q')
    if t == 12: return src.rd('d')
    raise ValueError(t)


def category(name):
    if name.startswith('per_layer_token_embd'): return 'PLE/engram table'
    if name.startswith('token_embd'): return 'token embedding'
    if name.startswith('output.') or name == 'output.weight': return 'LM head'
    m = re.match(r'blk\.(\d+)\.(.*)', name)
    if not m: return 'other global'
    rest = m.group(2)
    if 'nextn' in rest: return 'MTP (blk.N nextn)'
    if re.search(r'ffn_(gate|up|down|gate_up)_exps', rest): return 'routed experts'
    if 'shexp' in rest: return 'shared expert'
    if 'ffn_gate_inp' in rest: return 'router'
    if rest.startswith('ssm') or 'ssm_' in rest: return 'GDN (linear attn)'
    if rest.startswith('attn') or 'indexer' in rest: return 'attention (QSA+GDN proj)'
    if rest.startswith('hc') or '.hc_' in rest or 'hyper' in rest: return 'hyper-connections'
    return 'norms/other per-layer'


def breakdown(loc):
    src = Src(loc)
    assert src.rd('I') == 0x46554747, 'not GGUF'
    src.rd('I'); nt, nkv = src.rd('Q'), src.rd('Q')
    kv = {}
    for _ in range(nkv):
        k = src.s(); kv[k] = val(src, src.rd('I'))
    by_cat, by_cat_type, layers_with = defaultdict(int), defaultdict(lambda: defaultdict(int)), defaultdict(set)
    mtp_layer = None
    arch = kv.get('general.architecture')
    nblk = kv.get(f'{arch}.block_count'); nnext = kv.get(f'{arch}.nextn_predict_layers', 0) or 0
    if nblk and nnext: mtp_layer = nblk - nnext
    for _ in range(nt):
        name = src.s(); nd = src.rd('I'); dims = [src.rd('Q') for _ in range(nd)]; t = src.rd('I'); src.rd('Q')
        ne = 1
        for d in dims: ne *= d
        be, bb = GT[t]; size = ne // be * bb
        cat = category(name)
        m = re.match(r'blk\.(\d+)\.', name)
        if m and mtp_layer is not None and int(m.group(1)) >= mtp_layer: cat = 'MTP (blk.N nextn)'
        by_cat[cat] += size; by_cat_type[cat][TN.get(t, str(t))] += size
        if m: layers_with[cat].add(int(m.group(1)))
    return arch, kv, by_cat, by_cat_type


if __name__ == '__main__':
    out = {}
    for loc in sys.argv[1:]:
        arch, kv, bc, bct = breakdown(loc)
        tot = sum(bc.values())
        print(f'\n##### {loc.split("/")[-1]}  arch={arch}  total={tot / 2**30:.2f} GiB')
        keys = [k for k in kv if re.search(r'(block_count|nextn|expert_count|expert_used|context_length|head_count|key_length|value_length|indexer|ssm|full_attention|compress|sliding)', k)]
        for k in keys: print(f'   {k} = {kv[k]}')
        for c, b in sorted(bc.items(), key=lambda x: -x[1]):
            types = ', '.join(f'{t} {v / 2**30:.2f}' for t, v in sorted(bct[c].items(), key=lambda x: -x[1]))
            print(f'   {c:28s} {b / 2**30:7.2f} GiB   [{types}]')
        out[loc] = {c: b for c, b in bc.items()}
    json.dump(out, open('breakdown.json', 'a'), indent=1)
