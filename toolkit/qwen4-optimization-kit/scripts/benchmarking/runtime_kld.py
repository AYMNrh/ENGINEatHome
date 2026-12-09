#!/usr/bin/env python3
"""Runtime numerical fidelity of a Strata configuration (GSQ-RCO campaign, 2026-12-08).

llama.cpp's KLD (maxq/run_kld.sh) scores the STORED weights with llama.cpp's own kernels. This scores what Strata itself
computes: the same corpus chunks (token ids read from the llama.cpp base file), run through `strata generate` with the
configuration's own engine arguments (int8 KV, pack conversions, kernels, expert placement...), logits dumped for every
position (--dump-logits), and compared row by row with the base file's log-probabilities (Q8_K_XL + Q8_0 engram reference)
exactly as llama-perplexity does it (rows n_ctx/2 .. n_ctx-2 of each chunk, base log-probs below -16 skipped).

  python runtime_kld.py --base base-q8kxl-mix64.kld --config <srun/k_gsq_run config json> --chunks 0,8,16,24,32,40,48,56
                        --work <scratch dir> --label NAME --out results/runtime_kld.jsonl [--lib-dir <dll dir>]
"""
import argparse, json, math, os, struct, subprocess, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--config', required=True); ap.add_argument('--chunks', default='0,8,16,24,32,40,48,56')
ap.add_argument('--work', required=True); ap.add_argument('--label', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--lib-dir'); ap.add_argument('--keep', action='store_true'); ap.add_argument('--drop-flags', default='--stats')
a = ap.parse_args()
os.makedirs(a.work, exist_ok=True)

f = open(a.base, 'rb')
assert f.read(8) == b'_logits_'
n_ctx, = struct.unpack('<I', f.read(4)); n_vocab, n_chunk = struct.unpack('<ii', f.read(8))
tokens = np.frombuffer(f.read(4 * n_ctx * n_chunk), dtype=np.int32).reshape(n_chunk, n_ctx)
nv = 2 * ((n_vocab + 1) // 2) + 4; first = n_ctx // 2; rows = n_ctx - 1 - first; hdr = f.tell()

cfg = json.load(open(a.config))
args = list(cfg['args']); drop = set(a.drop_flags.split(',')) if a.drop_flags else set()
args = [x for x in args if x not in drop]
env = dict(os.environ, **(cfg.get('env') or {}))
if a.lib_dir: env['PATH'] = a.lib_dir + os.pathsep + env.get('PATH', '')

tot = dict(kld=0.0, kld2=0.0, n=0, same_top=0, nll=0.0, nll_base=0.0); per_chunk = []; t_start = time.time()
for c in [int(x) for x in a.chunks.split(',')]:
    # The native (GGUF) path never reaches --dump-logits (engine/src/program/generate.cpp), so the rows come from the decode
    # path itself: prompt = tokens[0..first], the true continuation forced with --spec-follow, and STRATA_LOGITS_DUMP
    # (core/verify.cpp) writes every verify window's logits: records {int32 'LOGS', T, n_vocab, rec, int64 pos0} + T rows.
    # With no drafter each window is one position; a later record for the same position wins.
    tf = os.path.join(a.work, f'chunk{c}.prompt'); ff = os.path.join(a.work, f'chunk{c}.follow'); df = os.path.join(a.work, f'chunk{c}.logits')
    open(tf, 'w').write(','.join(str(int(t)) for t in tokens[c][:first + 1]))
    open(ff, 'w').write(','.join(str(int(t)) for t in tokens[c][first + 1:]))
    if os.path.exists(df): os.remove(df)
    cmd = [cfg['exe'], *args, '--tokens-file', tf, '--spec-follow', ff, '--max-new', str(n_ctx - 1 - first)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cfg.get('cwd'), env=dict(env, STRATA_LOGITS_DUMP=df), capture_output=True, text=True, errors='replace')
    if p.returncode != 0 or not os.path.exists(df) or os.path.getsize(df) == 0:
        print('engine failed', p.returncode, (p.stderr or p.stdout)[-1500:]); sys.exit(2)
    f.seek(hdr + c * rows * nv * 2)
    base = np.frombuffer(f.read(rows * nv * 2), dtype=np.uint16).reshape(rows, nv)
    got = {}
    raw = np.fromfile(df, dtype=np.uint8); o = 0; windows = 0
    while o + 24 <= raw.size:
        magic, T, V, rec = np.frombuffer(raw[o:o + 16].tobytes(), dtype=np.int32); pos0 = int(np.frombuffer(raw[o + 16:o + 24].tobytes(), dtype=np.int64)[0])
        assert magic == 0x53474F4C and V == n_vocab, (magic, V)
        o += 24; blk = np.frombuffer(raw[o:o + T * V * 4].tobytes(), dtype=np.float32).reshape(T, V); o += T * V * 4; windows += 1
        for r in range(T): got[pos0 + r] = blk[r]
    ck = dict(kld=0.0, n=0, same_top=0)
    for pos in range(first, n_ctx - 1):
            if pos not in got: continue
            lg = got[pos].astype(np.float64)
            r = base[pos - first]
            sc, mn = np.frombuffer(r[:4].tobytes(), dtype=np.float32)
            lpb = sc * r[4:4 + n_vocab].astype(np.float64) + mn
            m = lg.max(); lse = m + math.log(np.exp(lg - m).sum()); lpr = lg - lse
            keep = lpb > -16.0
            kl = float((np.exp(lpb[keep]) * (lpb[keep] - lpr[keep])).sum())
            tok = tokens[c][pos + 1]
            ck['kld'] += kl; ck['n'] += 1; ck['same_top'] += int(lg.argmax() == lpb.argmax())
            tot['kld'] += kl; tot['kld2'] += kl * kl; tot['n'] += 1; tot['same_top'] += int(lg.argmax() == lpb.argmax())
            tot['nll'] += -lpr[tok]; tot['nll_base'] += -lpb[tok]
    per_chunk.append(dict(chunk=c, rows=ck['n'], kld=round(ck['kld'] / max(ck['n'], 1), 5), top1=round(ck['same_top'] / max(ck['n'], 1), 4), s=round(time.time() - t0, 1)))
    print(per_chunk[-1], flush=True)
    if not a.keep: os.remove(df)
n = tot['n']; mean = tot['kld'] / n; sd = math.sqrt(max(tot['kld2'] / n - mean * mean, 0) / n)
res = dict(label=a.label, time=time.strftime('%Y-%m-%d %H:%M:%S'), rows=n, chunks=a.chunks, mean_kld=round(mean, 5), kld_se=round(sd, 5),
           same_top=round(tot['same_top'] / n, 4), ppl_ratio=round(math.exp((tot['nll'] - tot['nll_base']) / n), 4),
           seconds=round(time.time() - t_start, 1), exe=cfg['exe'], args=args, per_chunk=per_chunk)
open(a.out, 'a').write(json.dumps(res) + '\n')
print(json.dumps({k: v for k, v in res.items() if k not in ('args', 'per_chunk')}))
