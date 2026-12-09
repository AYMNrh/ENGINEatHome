#!/usr/bin/env python3
"""Render a kit profile (profiles/<name>/profile.json) into a concrete Strata serve config.

Profiles contain ${VAR} placeholders instead of personal paths. Values come from, in order:
  --set VAR=VALUE  >  environment variables  >  <STRATA_RUNTIME>/runtime.json (written by install_strata.py)
Defaults: KIT = this kit's root folder, LOG_DIR = <KIT>/logs.

Required variables for the shipped profiles:
  STRATA_RUNTIME  folder created by scripts/installation/install_strata.py (holds runtime.json)
  MODELS_DIR      folder holding converted models (layout: see QUICKSTART.md, "Folder layout")

Flag overrides change engine arguments without editing the profile (flag name without the leading dashes):
  --override spec=4 --override suffix-draft=0      (a flag without a value: --override stats=)

  python render_profile.py profiles/server-iq4xs/profile.json --out logs/server-iq4xs.json --port 8097
  python render_profile.py profiles/desktop-gsq-fast/profile.json --print            (show the engine command line)
"""
import argparse, json, os, re, sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
VAR = re.compile(r'\$\{([A-Z0-9_]+)\}')


def runtime_values(env):
    rt = env.get('STRATA_RUNTIME')
    if not rt:
        return {}
    f = Path(rt) / 'runtime.json'
    if not f.exists():
        return {}
    data = json.loads(f.read_text(encoding='utf-8'))
    return {k: str(v) for k, v in data.items() if isinstance(v, (str, int))}


def resolve(value, env, missing):
    if isinstance(value, str):
        def sub(m):
            k = m.group(1)
            if k not in env:
                missing.add(k)
                return m.group(0)
            return env[k]
        return VAR.sub(sub, value)
    if isinstance(value, list):
        return [resolve(v, env, missing) for v in value]
    if isinstance(value, dict):
        return {k: resolve(v, env, missing) for k, v in value.items()}
    return value


def parse_override(o):
    flag, sep, val = o.partition('=')
    if not sep or not flag:
        raise SystemExit(f'bad --override {o!r}: use FLAG=VALUE, e.g. spec=4')
    return '--' + flag.lstrip('-'), val


def apply_overrides(args, overrides):
    args = list(args)
    for flag, val in map(parse_override, overrides):
        if flag in args:
            i = args.index(flag)
            if i + 1 < len(args) and not args[i + 1].startswith('--'):
                args[i + 1] = val
            else:
                args.insert(i + 1, val)
        else:
            args += [flag, val] if val != '' else [flag]
    return args


def render(profile_path, sets=(), overrides=(), port=None):
    prof = json.loads(Path(profile_path).read_text(encoding='utf-8'))
    env = {'KIT': KIT.as_posix(), 'LOG_DIR': (KIT / 'logs').as_posix()}
    env.update(runtime_values(os.environ))
    env.update({k: v for k, v in os.environ.items() if VAR.fullmatch('${' + k + '}')})
    for s in sets:
        k, _, v = s.partition('=')
        env[k] = v
    env.update(runtime_values(env))   # a --set STRATA_RUNTIME also loads its runtime.json
    for s in sets:                    # explicit --set still wins over runtime.json
        k, _, v = s.partition('=')
        env[k] = v
    missing = set()
    cfg = resolve({k: v for k, v in prof.items() if not k.startswith('_')}, env, missing)
    if missing:
        raise SystemExit(f'unresolved placeholders: {", ".join(sorted(missing))} '
                         f'(set them as environment variables or with --set NAME=VALUE)')
    cfg['args'] = apply_overrides(cfg['args'], overrides)
    if port:
        cfg['port'] = int(port)
    return cfg


def check_paths(cfg):
    """Return the configured files/directories that do not exist (paths only, flags ignored)."""
    out = []
    for key in ('exe', 'cwd', 'tokenizer'):
        if cfg.get(key) and not Path(cfg[key]).exists():
            out.append(f'{key}: {cfg[key]}')
    a = cfg['args']
    for i, x in enumerate(a[:-1]):
        if x in ('--pack', '--native', '--native-dense-gguf', '--ple-gguf', '--expert-profile', '--mtp', '--mtp-draft-vocab') \
                and not Path(a[i + 1]).exists():
            out.append(f'{x} {a[i + 1]}')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('profile', help='profiles/<name>/profile.json')
    ap.add_argument('--out', help='write the rendered config here')
    ap.add_argument('--set', action='append', default=[], metavar='VAR=VALUE')
    ap.add_argument('--override', action='append', default=[], metavar='FLAG=VALUE',
                    help='replace/add one engine flag, e.g. --override spec=4')
    ap.add_argument('--port', type=int)
    ap.add_argument('--print', action='store_true', help='print the engine command line')
    ap.add_argument('--no-check', action='store_true', help='do not verify that the referenced files exist')
    a = ap.parse_args()
    cfg = render(a.profile, a.set, a.override, a.port)
    if not a.no_check:
        miss = check_paths(cfg)
        if miss:
            print('missing files (prepare them first, or pass --no-check):', *miss, sep='\n  ', file=sys.stderr)
            sys.exit(2)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(cfg, indent=1) + '\n', encoding='utf-8')
        print('wrote', a.out)
    if a.print or not a.out:
        print(cfg['exe'], ' '.join(cfg['args']))
