#!/usr/bin/env python3
"""Prepare downloaded Qwen4-35B-A3B GGUFs for Strata (the exact recipe of the validated profiles).

Dry run by default: prints every command and the disk it needs. Add --run to execute.

  python convert_qwen4.py --models-dir D:/qwen4-models --model gsq-iq3xxs           [--run]
  python convert_qwen4.py --models-dir D:/qwen4-models --model mtp-1207             [--run]
  python convert_qwen4.py --models-dir D:/qwen4-models --model mixq6                [--run]   (custom Q6_K experts + BF16 dense)
Models: gsq-iq3xxs, gsq-iq3s, ud-iq4xs, ud-q4kxl, mixq6, mtp-1207.

Steps (all from the Strata v0.2.29 `terminal/tools`, run with the runtime's Python; STRATA_RUNTIME must point to the
folder made by install_strata.py):
  weights  qwen4_split_gguf.py  shard 1 -> <model>/qwen4-35b-a3b-trunk40.gguf  (byte-exact trunk view: merged tensors
                                split, the MTP block and the Engram table left out; the Engram is read from shard 2)
           iq_pack.py --compat-bf16 -> <model>/pack-trunk40  (index + small dense tensors; experts stay in the trunk)
  mixq6    mix_gguf.py first: UD-Q6_K_XL shard 1 + the 300 dense projections that are BF16 in UD-Q8_K_XL, read by HTTP
           range requests from the pinned donor (no 40 GB download); then split + pack as above
  mtp-1207 qwen4_mtp_rt.py --experts iq4_nl: the 2026-12-07 MTP sidecar -> <models>/mtp-1207-iq4nl, plus the kit's
           143,013-token draft vocabulary (profiles/common/draft_vocab_latin143k.bin)
Writes <out>/converted.sha256. The source shard is kept unless you pass --delete-source after a successful run
(keep it if you may convert again; never keep two copies of the same checkpoint by accident).
"""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
MAN = json.loads((KIT / 'scripts/downloads/models.json').read_text(encoding='utf-8'))['components']
SRC = {'gsq-iq3xxs': 'gsq-iq3xxs-shard1', 'gsq-iq3s': 'gsq-iq3s-shard1', 'ud-iq4xs': 'ud-iq4xs-shard1',
       'ud-q4kxl': 'ud-q4kxl-shard1', 'mixq6': 'ud-q6kxl-shard1', 'mtp-1207': 'mtp-1207-q8_0'}
DONOR = ('https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/'
         'UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf')
TAKE = r'\.(attn_(q|k|v|output|qkv_gate)|ssm_out|ffn_(gate|up|down)_shexp|hc_(attn|ffn)_up)\.weight$'
VOCAB_SHA = '6c55cd1a44ea1b48cffbcac8996d95d5046503508f8eb93f5fa86c4b42165963'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(16 * 2 ** 20), b''): h.update(b)
    return h.hexdigest()


def free_bytes(p):
    p = Path(p)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free if p.exists() else 0


def runtime():
    rt = os.environ.get('STRATA_RUNTIME')
    if not rt or not (Path(rt) / 'runtime.json').exists():
        raise SystemExit('set STRATA_RUNTIME to the folder created by scripts/installation/install_strata.py')
    return json.loads((Path(rt) / 'runtime.json').read_text(encoding='utf-8'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models-dir', required=True)
    ap.add_argument('--model', required=True, choices=sorted(SRC))
    ap.add_argument('--shard1', help='override the input file (default: where download_models.py put it)')
    ap.add_argument('--run', action='store_true', help='execute (default: dry run)')
    ap.add_argument('--delete-source', action='store_true', help='after a verified conversion, delete the downloaded input')
    a = ap.parse_args()
    md = Path(a.models_dir).expanduser()
    c = MAN[SRC[a.model]]
    src = Path(a.shard1) if a.shard1 else md / c['dest'] / c.get('save_as', Path(c['file']).name)
    rt = runtime() if a.run else {'STRATA_PYTHON': '<runtime python>', 'STRATA_TERMINAL': '<runtime terminal>'}
    py, tools = rt['STRATA_PYTHON'], Path(rt['STRATA_TERMINAL']) / 'tools'
    steps, outputs = [], []
    if a.model == 'mtp-1207':
        out = md / 'mtp-1207-iq4nl'
        steps.append([py, str(tools / 'qwen4_mtp_rt.py'), '--gguf', str(src), '--out', str(out), '--experts', 'iq4_nl'])
        need = 0.6e9
        outputs = [out / 'experts.bin', out / 'dense.bin']
    else:
        out = md / a.model
        trunk = out / 'qwen4-35b-a3b-trunk40.gguf'
        shard = src
        need = c['size'] * 1.1
        if a.model == 'mixq6':
            shard = out / 'mix-q6e-bf16d-00001-of-00002.gguf'
            steps.append([sys.executable, str(KIT / 'scripts/conversion/mix_gguf.py'), '--base', str(src), '--donor', DONOR,
                          '--out', str(shard), '--take', TAKE, '--expected-replacements', '300', '--manifest', str(out / 'mix-provenance.json')])
            need = c['size'] * 2.2
        steps.append([py, str(tools / 'qwen4_split_gguf.py'), '--gguf', str(shard), '--out', str(trunk)])
        steps.append([py, str(tools / 'iq_pack.py'), '--gguf', str(trunk), '--out', str(out / 'pack-trunk40'), '--compat-bf16'])
        outputs = [trunk, out / 'pack-trunk40' / 'dense.bin']
    free = free_bytes(md)
    print(f'input : {src} ({"present" if src.exists() else "MISSING"})\noutput: {out}\ndisk  : need ~{need / 1e9:.0f} GB, free {free / 1e9:.0f} GB')
    for s in steps:
        print('  $', ' '.join(f'"{x}"' if ' ' in x else x for x in s))
    if not a.run:
        print('dry run: re-run with --run'); return
    if not src.exists():
        raise SystemExit(f'input missing: {src} (run scripts/downloads/download_models.py first)')
    if free < need + 5e9:
        raise SystemExit('not enough disk for this conversion (+5 GB headroom); nothing done')
    print('verifying input checksum ...')
    if src.stat().st_size != c['size'] or sha256(src) != c['sha256']:
        raise SystemExit('input checksum mismatch: re-download it; nothing converted')
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=rt['STRATA_TERMINAL'])
    for s in steps:
        print('$', ' '.join(s), flush=True)
        r = subprocess.run(s, cwd=rt['STRATA_TERMINAL'], env=env)
        if r.returncode:
            raise SystemExit(f'step failed (exit {r.returncode}); partial outputs left in {out} for inspection')
    if a.model == 'mtp-1207':
        v = KIT / 'profiles/common/draft_vocab_latin143k.bin'
        if sha256(v) != VOCAB_SHA:
            raise SystemExit('kit draft vocabulary checksum mismatch')
        shutil.copy2(v, out / 'draft_vocab.bin')
        outputs.append(out / 'draft_vocab.bin')
    if a.model == 'mixq6':
        shard.unlink()   # the intermediate mixed shard: the trunk + pack replace it
    lines = [f'{sha256(p)}  {p.relative_to(md).as_posix()}' for p in outputs if p.exists()]
    (out / 'converted.sha256').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    if a.delete_source:
        src.unlink(); print('deleted source', src)
    print('done:', out)


if __name__ == '__main__':
    main()
