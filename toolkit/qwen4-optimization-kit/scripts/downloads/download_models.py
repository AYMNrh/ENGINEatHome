#!/usr/bin/env python3
"""Download exactly the files one kit profile needs, pinned to a revision and verified by SHA256.

Plan-only by default (lists files, sizes, disk check). Add --download to fetch.

  python download_models.py --profile desktop-gsq-fast --models-dir D:/qwen4-models
  python download_models.py --profile desktop-gsq-fast --models-dir D:/qwen4-models --download [--connections 8]
  python download_models.py --verify --models-dir D:/qwen4-models          (re-hash every file present)

Safety:
  * Checks free disk for the downloads AND the conversion that follows (trunk + pack ~= shard 1 size) before starting.
  * A file counts as done only after a full SHA256 match. pdl.py keeps a per-chunk progress file (<file>.chunks) so an
    interrupted download resumes, and every chunk has a 300 s deadline and 8 retries (a stalled connection cannot hang it).
  * A stale "done" marker is never trusted: an existing file is re-hashed before it is skipped.
  * Files shared by several profiles (the Engram tables, the MTP sidecar) are stored once.
  * Public files need no token. For gated mirrors set HF_TOKEN in the environment (never pass it as an argument).
"""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAN = json.loads((HERE / 'models.json').read_text(encoding='utf-8'))
CONVERT_FACTOR = {'gsq-iq3xxs-shard1': 1.1, 'gsq-iq3s-shard1': 1.1, 'ud-iq4xs-shard1': 1.0, 'ud-q4kxl-shard1': 1.0,
                  'ud-q6kxl-shard1': 2.2, 'engram-q8_0': 0, 'engram-iq4_nl': 0, 'mtp-1207-q8_0': 0.3}   # conversion outputs / input


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(16 * 2 ** 20), b''): h.update(b)
    return h.hexdigest()


def target(models_dir, c):
    return Path(models_dir) / c['dest'] / c.get('save_as', Path(c['file']).name)


def url(c):
    return f"https://huggingface.co/{c['repo']}/resolve/{c['revision']}/{c['file']}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profile', choices=sorted(MAN['profiles']))
    ap.add_argument('--models-dir', required=True)
    ap.add_argument('--download', action='store_true', help='actually download (default: plan only)')
    ap.add_argument('--verify', action='store_true', help='hash every manifest file present in --models-dir')
    ap.add_argument('--connections', type=int, default=8)
    a = ap.parse_args()
    md = Path(a.models_dir).expanduser()
    if a.verify:
        for k, c in MAN['components'].items():
            t = target(md, c)
            if t.exists():
                ok = t.stat().st_size == c['size'] and sha256(t) == c['sha256']
                print(f'{"OK " if ok else "BAD"} {k:20s} {t}')
        return
    if not a.profile:
        ap.error('--profile is required (or use --verify)')
    comps = MAN['profiles'][a.profile]
    need_dl, need_conv = 0, 0
    print(f'profile {a.profile}:')
    for k in comps:
        c = MAN['components'][k]; t = target(md, c)
        have = t.exists() and t.stat().st_size == c['size']
        print(f"  {k:20s} {c['size'] / 1e9:6.2f} GB  {'present (will re-verify)' if have else 'to download'}  -> {t}")
        print(f"  {'':20s} {url(c)}")
        if not have: need_dl += c['size']
        need_conv += c['size'] * CONVERT_FACTOR.get(k, 1)
    q = md
    while not q.exists() and q != q.parent: q = q.parent
    if not q.exists(): raise SystemExit(f'{md}: no such drive')
    free = shutil.disk_usage(q).free
    need = need_dl + need_conv + 10e9
    print(f'disk: {free / 1e9:.0f} GB free; downloads {need_dl / 1e9:.0f} GB + conversion {need_conv / 1e9:.0f} GB + 10 GB headroom = {need / 1e9:.0f} GB')
    if free < need:
        raise SystemExit('NOT ENOUGH DISK: free space first or choose another --models-dir (nothing downloaded)')
    if not a.download:
        print('plan only: re-run with --download'); return
    md.mkdir(parents=True, exist_ok=True)
    for k in comps:
        c = MAN['components'][k]; t = target(md, c)
        t.parent.mkdir(parents=True, exist_ok=True)
        if t.exists() and t.stat().st_size == c['size'] and not Path(str(t) + '.chunks').exists():
            print(f'verifying existing {t.name} ...')
            if sha256(t) == c['sha256']:
                print('  OK, skipped'); continue
            print('  checksum mismatch: downloading again')
        r = subprocess.run([sys.executable, str(HERE / 'pdl.py'), url(c), str(t), str(c['size']), c['sha256'], str(a.connections)])
        if r.returncode != 0:
            raise SystemExit(f'{k}: download or checksum failed (exit {r.returncode}); re-run to resume')
    print('all files verified.')


if __name__ == '__main__':
    main()
