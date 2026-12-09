#!/usr/bin/env python3
"""Create an API key file for the Strata servers and the gateway (standard library only).

  python new_api_key.py D:/qwen4/secrets/client-keys.txt          (one key per line; appends if the file exists)
  python new_api_key.py ~/llm/secrets/backend-key.txt --replace

The key is 32 random bytes (secrets.token_urlsafe), prefixed "sk-local-". It is written to the file and NEVER printed,
unless you add --print (do that only on your own screen, then copy it into your client's environment variable).
Permissions: Linux/macOS chmod 600; Windows: inheritance removed, only the current user gets access (icacls).
Use three files: backend-key.txt (gateway -> servers), client-keys.txt (clients -> gateway, one line per device, so you
can revoke a single laptop by deleting its line and restarting the gateway), admin-keys.txt (mode switching).
"""
import argparse, os, secrets, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('file'); ap.add_argument('--replace', action='store_true', help='overwrite instead of appending a line')
ap.add_argument('--print', action='store_true', help='also print the new key (careful: terminal history, screen sharing)')
a = ap.parse_args()
p = Path(os.path.expanduser(a.file))
p.parent.mkdir(parents=True, exist_ok=True)
key = 'sk-local-' + secrets.token_urlsafe(32)
lines = [] if a.replace or not p.exists() else [l for l in p.read_text().splitlines() if l.strip()]
p.write_text('\n'.join(lines + [key]) + '\n')
if os.name == 'nt':
    user = os.environ.get('USERNAME', '')
    r = subprocess.run(['icacls', str(p), '/inheritance:r', '/grant:r', f'{user}:(R,W)'], capture_output=True, text=True)
    if r.returncode:
        print('WARNING: could not restrict permissions:', r.stdout.strip(), r.stderr.strip())
else:
    os.chmod(p, 0o600)
print(f'{"wrote" if len(lines) == 0 else "appended"} a key to {p} ({len(lines) + 1} key(s) in the file); permissions restricted')
if a.print:
    print(key)
