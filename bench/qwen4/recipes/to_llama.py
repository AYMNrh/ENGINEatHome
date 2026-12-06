"""Strata trunk40 GGUF -> llama.cpp-loadable shard 1 (re-merges the split tensors, adds split.* keys so the engram
shard beside it is found). The MTP block stays out (block_count 40, no nextn): fine for perplexity / KLD.

  python to_llama.py --trunk TRUNK40.gguf --out OUT-00001-of-00002.gguf
"""
import argparse, re, struct, time
from mix_gguf import Src, parse

PAIRS = [('attn_qkv', 'attn_gate', 'attn_qkv_gate'), ('ssm_beta', 'ssm_alpha', 'ssm_beta_alpha'),
         ('hc_attn_down', 'hc_attn_inject', 'hc_attn_down_inject'), ('hc_ffn_down', 'hc_ffn_inject', 'hc_ffn_down_inject')]


def kv(key, typ, fmt, val):
    k = key.encode(); return struct.pack('<Q', len(k)) + k + struct.pack('<I', typ) + struct.pack('<' + fmt, val)


ap = argparse.ArgumentParser(); ap.add_argument('--trunk', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
src = Src(a.trunk); T = parse(src); al = T['align']
byname = {t['name']: t for t in T['tensors']}
plan, used = [], set()
for t in T['tensors']:
    if t['name'] in used: continue
    m = re.match(r'(blk\.\d+\.)(\w+)\.weight$', t['name'])
    merged = None
    if m:
        for p1, p2, out in PAIRS:
            if m.group(2) == p1:
                t2 = byname[m.group(1) + p2 + '.weight']
                assert t['type'] == t2['type'] and t['dims'][0] == t2['dims'][0], (t['name'], t['type'], t2['type'])
                merged = (m.group(1) + out + '.weight', [t['dims'][0], t['dims'][1] + t2['dims'][1]], t['type'], [t, t2])
                used.add(t2['name'])
    plan.append(merged or (t['name'], t['dims'], t['type'], [t]))
n_total = len(plan) + 1   # + the engram tensor in shard 2
kvraw = T['kv_raw'] + kv('split.no', 2, 'H', 0) + kv('split.count', 2, 'H', 2) + kv('split.tensors.count', 5, 'i', n_total)
hdr = bytearray(b'GGUF' + struct.pack('<IQQ', T['ver'], len(plan), T['nkv'] + 3) + kvraw)
off, offs = 0, []
for name, dims, typ, parts in plan:
    nb = name.encode(); size = sum(p['nbytes'] for p in parts)
    hdr += struct.pack('<Q', len(nb)) + nb + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', typ, off)
    offs.append(off); off += (size + al - 1) // al * al
hdr += b'\0' * ((-len(hdr)) % al)
t0 = time.time()
with open(a.out, 'xb') as f:
    f.write(hdr)
    for (name, dims, typ, parts), o in zip(plan, offs):
        size = 0
        for p in parts:
            q = 0
            while q < p['nbytes']:
                n = min(64 << 20, p['nbytes'] - q); f.write(src.read(p['abs'] + q, n)); q += n
            size += p['nbytes']
        f.write(b'\0' * ((-size) % al))
print(f'wrote {a.out}: {len(plan)} tensors (+1 engram in shard 2), {sum(1 for p in plan if len(p[3]) == 2)} merged, {(len(hdr) + off) / 2**30:.2f} GiB, {time.time() - t0:.0f} s')
