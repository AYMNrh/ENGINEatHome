#!/usr/bin/env python3
"""Install the validated Strata engine (v0.2.29 release = engine 0.1.77) into one folder, verified by SHA256.

Plan-only by default: prints what it would download and where. Add --install to do it.

  python install_strata.py --dest D:/llm/strata-0.1.77                     (plan)
  python install_strata.py --dest D:/llm/strata-0.1.77 --install           (download, verify, extract, venv, runtime.json)
  python install_strata.py --dest ~/llm/strata-0.1.77 --package linux-cuda12 --install

What it does with --install:
  1. downloads the prebuilt engine package for your platform from the GitHub release and checks its SHA256
     (the GitHub API digest of the release asset, recorded below);
  2. downloads the v0.2.29 source archive (it provides `terminal/`: the OpenAI-compatible serving layer and the
     conversion tools) - GitHub regenerates source archives, so its checksum is printed, not enforced;
  3. extracts both under --dest (engine/ and src/), creates a Python venv (venv/) with terminal/requirements.txt;
  4. writes <dest>/runtime.json with STRATA_EXE, STRATA_TERMINAL, STRATA_LIB_DIR, STRATA_PYTHON for the profiles.
Nothing outside --dest is modified (no PATH, registry, services or drivers). Re-running skips verified downloads.
Driver requirement: CUDA 13 packages need an R580+ driver (nvidia-smi shows "CUDA Version" 13.x or newer); CUDA 12 packages
need R575+. Prebuilt archs: Windows cuda13 sm_75/86/89/120; Linux cuda12 sm_60-120 (both validated machines covered).
"""
import argparse, hashlib, json, os, platform, shutil, subprocess, sys, tarfile, urllib.request
from pathlib import Path

REL = 'https://github.com/Niko1221/Strata/releases/download/v0.2.29/'
PACKAGES = {   # name: (asset, bytes, sha256)  - from the GitHub release v0.2.29 asset digests
    'windows-cuda13': ('strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda13.tar.gz', 694765674,
                       '01fadbf3d2e33d00c9a1be936c80a99563525a59e82b1d6fd6141341fc52b808'),
    'windows-cuda12': ('strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda12.tar.gz', 1165028368,
                       '7960a610a567d6cc3c3c14e5ca88edac75b2de9f51f4d9be1f95165d7638db8a'),
    'linux-cuda12': ('strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda12.tar.gz', 1192429244,
                     'e6e77574c29c99a69d4c3997058c7fbc15a4db94b6bdb4de3403d03264f9104c'),
    'linux-cuda13': ('strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda13.tar.gz', 717974995,
                     'd158125045a892f4e403f633b00c272c32ff5de99dbc5c36f4581b9a098c7c41'),
}
VALIDATED = {'windows-cuda13': 'RTX 5070 Ti desktop (native Windows)', 'linux-cuda12': 'RTX 2080 Ti server (Ubuntu)'}
SOURCE = ('https://github.com/Niko1221/Strata/archive/refs/tags/v0.2.29.tar.gz', 'Strata-src-v0.2.29.tar.gz',
          'ae410010d8eec6157e40fc097fb0c8194c828f21da46466521b3e0cdcf845cf8')   # as downloaded 2026-12-08 (informational)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(16 * 2 ** 20), b''): h.update(b)
    return h.hexdigest()


def fetch(url, out):
    tmp = Path(str(out) + '.part')
    print(f'downloading {url}')
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'qwen4-kit'}), timeout=120) as r, open(tmp, 'wb') as f:
        total, got = int(r.headers.get('Content-Length') or 0), 0
        while True:
            b = r.read(8 * 2 ** 20)
            if not b: break
            f.write(b); got += len(b)
            if total: print(f'\r  {got / 1e6:,.0f} / {total / 1e6:,.0f} MB', end='', flush=True)
    print()
    os.replace(tmp, out)


def extract(archive, dest, strip=0):
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            parts = Path(m.name).parts[strip:]
            if not parts or '..' in parts or Path(m.name).is_absolute(): continue
            m.name = str(Path(*parts))
            t.extract(m, dest, filter='data') if sys.version_info >= (3, 12) else t.extract(m, dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dest', required=True, help='install folder (e.g. D:/llm/strata-0.1.77)')
    ap.add_argument('--package', choices=PACKAGES, help='default: windows-cuda13 on Windows, linux-cuda12 on Linux')
    ap.add_argument('--install', action='store_true', help='actually download and install (default: plan only)')
    ap.add_argument('--python', default=sys.executable, help='Python 3.10+ used to create the venv')
    a = ap.parse_args()
    pkg = a.package or ('windows-cuda13' if os.name == 'nt' else 'linux-cuda12')
    asset, size, want = PACKAGES[pkg]
    dest = Path(a.dest).expanduser().resolve()
    dl = dest / 'downloads'
    print(f'package : {asset} ({size / 1e9:.2f} GB) - {VALIDATED.get(pkg, "not used in our validation; expected to work")}')
    print(f'source  : {SOURCE[0]}')
    print(f'dest    : {dest}  (needs ~{(size * 2.6 + 0.4e9) / 1e9:.1f} GB during install)')
    q = dest
    while not q.exists() and q != q.parent: q = q.parent
    free = shutil.disk_usage(q).free if q.exists() else 0
    if free < size * 2.6 + 0.4e9:
        raise SystemExit(f'not enough free space at {dest.anchor}: {free / 1e9:.1f} GB')
    if not a.install:
        print('plan only: re-run with --install'); return
    dl.mkdir(parents=True, exist_ok=True)
    pf = dl / asset
    if not (pf.exists() and pf.stat().st_size == size and sha256(pf) == want):
        fetch(REL + asset, pf)
    got = sha256(pf)
    if got != want:
        raise SystemExit(f'SHA256 mismatch for {asset}: {got} (expected {want}); file left for inspection, nothing installed')
    print('package sha256 OK')
    sf = dl / SOURCE[1]
    if not sf.exists():
        fetch(SOURCE[0], sf)
    s = sha256(sf)
    print(f'source sha256 {s} ({"matches" if s == SOURCE[2] else "differs from"} the archive we used; GitHub may regenerate archives)')
    extract(pf, dest / 'engine')
    extract(sf, dest / 'src', strip=1)
    exe = next((p for p in (dest / 'engine').rglob('strata.exe' if os.name == 'nt' else 'strata') if p.is_file()), None)
    if not exe:
        raise SystemExit('engine binary not found in the package')
    terminal = dest / 'src' / 'terminal'
    venv = dest / 'venv'
    if not venv.exists():
        subprocess.run([a.python, '-m', 'venv', str(venv)], check=True)
    py = venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    subprocess.run([str(py), '-m', 'pip', 'install', '-r', str(terminal / 'requirements.txt')], check=True)
    if os.name != 'nt':
        exe.chmod(0o755)
    rt = dict(STRATA_EXE=exe.as_posix(), STRATA_TERMINAL=terminal.as_posix(), STRATA_LIB_DIR=exe.parent.as_posix(),
              STRATA_PYTHON=py.as_posix(), STRATA_SRC=(dest / 'src').as_posix(), package=asset, package_sha256=want, release='v0.2.29')
    (dest / 'runtime.json').write_text(json.dumps(rt, indent=1) + '\n', encoding='utf-8')
    v = subprocess.run([str(exe), '--version'], capture_output=True, text=True, cwd=str(exe.parent)).stdout.strip()
    print(f'installed: {exe}  {v}\nwrote {dest / "runtime.json"}\nnext: set STRATA_RUNTIME={dest}')


if __name__ == '__main__':
    main()
