#!/usr/bin/env python3
"""Does Strata's preparation keep the GSQ-RCO tensor formats?  (GSQ-RCO campaign, 2026-12-08)

  python format_check.py --tools <strata>/terminal/tools --alloc <rco-allocation.txt> --orig <shard1.gguf>
                         --trunk <trunk40.gguf> --pack <pack-trunk40> [--ple <engram.gguf> ...] [--ref-shard1 <unsloth shard1>] --out report.json

1. original file vs the published RCO allocation (type of every tensor);
2. trunk view vs original (type AND bytes of every tensor the trunk keeps);
3. the pack's native expert table (per-layer gate/up and down types, offsets into the trunk) vs the allocation;
4. the pack's conversions.json: which tensors the engine gets in another form, from which type, exact or rounded;
5. n-gram (engram) files: tensor name, shape and type, and the PLE metadata of the model file vs a reference shard 1.
"""
import argparse, collections, hashlib, json, pathlib, sys

ap = argparse.ArgumentParser()
for a in ('--tools', '--alloc', '--orig', '--trunk', '--pack', '--out'): ap.add_argument(a, required=True)
ap.add_argument('--ple', action='append', default=[]); ap.add_argument('--ref-shard1')
a = ap.parse_args()
sys.path.insert(0, a.tools)
import gguf_reader as G  # noqa: E402

rep = {}
alloc = {}
for line in open(a.alloc, encoding='utf8'):
    if line.startswith('#') or ':' not in line: continue
    k, v = line.rsplit(':', 1); alloc[k.strip()] = v.strip()
orig = G.GGUFFile(pathlib.Path(a.orig)); trunk = G.GGUFFile(pathlib.Path(a.trunk))
O = {t.name: t for t in orig.tensors}; T = {t.name: t for t in trunk.tensors}

# 1. original vs allocation
mism = [(n, alloc[n], O[n].type_name) for n in alloc if n in O and alloc[n] != O[n].type_name]
rep['orig_vs_alloc'] = dict(alloc_tensors=len(alloc), orig_tensors=len(O), missing_in_orig=[n for n in alloc if n not in O][:10],
                            type_mismatches=mism[:20], n_type_mismatches=len(mism),
                            orig_type_counts=dict(collections.Counter(t.type_name for t in orig.tensors)))

# 2. trunk vs original: types and bytes
def span(f, ti, nxt):
    return f.data_start + ti.offset, ti.expected_bytes()
same_t = diff_t = same_b = diff_b = 0; only_trunk = []; dropped = sorted(set(O) - set(T)); bad = []
fo = open(a.orig, 'rb'); ft = open(a.trunk, 'rb')
for n, t in T.items():
    if n not in O: only_trunk.append(n); continue
    o = O[n]
    if o.type_name != t.type_name or o.shape != t.shape: diff_t += 1; bad.append((n, o.type_name, t.type_name)); continue
    same_t += 1
    nb = o.expected_bytes()
    fo.seek(orig.data_start + o.offset); ft.seek(trunk.data_start + t.offset)
    ho, ht = hashlib.sha256(), hashlib.sha256(); left = nb
    while left:
        k = min(left, 64 << 20); ho.update(fo.read(k)); ht.update(ft.read(k)); left -= k
    if ho.digest() == ht.digest(): same_b += 1
    else: diff_b += 1; bad.append((n, 'bytes differ'))
rep['trunk_vs_orig'] = dict(trunk_tensors=len(T), same_type=same_t, type_or_shape_changed=diff_t, bytes_identical=same_b, bytes_changed=diff_b,
                            changed=bad[:20], dropped_from_trunk=dropped[:40], n_dropped=len(dropped), only_in_trunk=only_trunk[:20], n_only_in_trunk=len(only_trunk))

# 3. native experts table vs allocation
NE = [l.split() for l in open(pathlib.Path(a.pack) / 'native_experts.txt') if l.strip() and not l.startswith('#')]
ne_bad = []
for row in NE:
    L, gu, d = int(row[0]), G.GGML_TYPES[int(row[1])], G.GGML_TYPES[int(row[2])]
    want_g, want_u, want_d = (alloc.get(f'blk.{L}.ffn_{k}_exps.weight') for k in ('gate', 'up', 'down'))
    if not (gu == want_g == want_u and d == want_d): ne_bad.append((L, gu, d, want_g, want_u, want_d))
rep['native_experts_vs_alloc'] = dict(layers=len(NE), mismatches=ne_bad,
                                      gate_up_types=dict(collections.Counter(G.GGML_TYPES[int(r[1])] for r in NE)),
                                      down_types=dict(collections.Counter(G.GGML_TYPES[int(r[2])] for r in NE)))

# 4. conversions
conv = json.load(open(pathlib.Path(a.pack) / 'conversions.json'))['tensors']
by = collections.Counter((c['src_type'], c['dst_type'], c['exact']) for c in conv)
rco_kinds = ('attn_qkv_gate', 'ssm_out', 'attn_q.', 'attn_output', 'output.weight', '_exps')
touched_rco = [(c['name'], c['src_type'], c['dst_type'], c['exact'], c['max_abs_err']) for c in conv if any(k in c['name'] for k in rco_kinds)]
rep['pack_conversions'] = dict(n=len(conv), by_type=[dict(src=s, dst=d, exact=e, n=k) for (s, d, e), k in sorted(by.items())],
                               max_abs_err=max((c['max_abs_err'] or 0) for c in conv),
                               rco_searched_tensors_converted=touched_rco,
                               names_rounded_sample=[c['name'] for c in conv if not c['exact']][:12])

# 5. engram files and PLE metadata
def ple_meta(f):
    return {k: (v if not isinstance(v, (list, tuple)) or len(v) < 16 else f'<array {len(v)}>') for k, v in f.metadata.items()
            if any(s in k.lower() for s in ('ple', 'ngram', 'engram', 'per_layer', 'split', 'hash'))}
rep['ple'] = []
for p in a.ple:
    f = G.GGUFFile(pathlib.Path(p))
    rep['ple'].append(dict(file=p, tensors=[dict(name=t.name, shape=t.shape, type=t.type_name) for t in f.tensors][:8], meta=ple_meta(f)))
rep['model_ple_meta'] = ple_meta(orig)
if a.ref_shard1:
    ref = G.GGUFFile(pathlib.Path(a.ref_shard1)); rm = ple_meta(ref)
    rep['ref_shard1_ple_meta'] = rm
    keys = set(rm) | set(rep['model_ple_meta'])
    rep['ple_meta_differences'] = {k: (rm.get(k), rep['model_ple_meta'].get(k)) for k in sorted(keys) if rm.get(k) != rep['model_ple_meta'].get(k)}
    rep['all_meta_differences'] = {k: (str(ref.metadata.get(k))[:80], str(orig.metadata.get(k))[:80]) for k in sorted(set(ref.metadata) | set(orig.metadata))
                                   if ref.metadata.get(k) != orig.metadata.get(k) and not k.startswith('tokenizer.ggml.')}
json.dump(rep, open(a.out, 'w'), indent=1, default=str)
print(json.dumps({k: (v if k not in ('ple',) else '...') for k, v in rep.items()}, indent=1, default=str)[:9000])
