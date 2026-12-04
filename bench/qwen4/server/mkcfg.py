"""Write a Strata run config for the q4lab server tests. usage: mkcfg.py OUT.json NAME [extra engine args...]
Model dir / engram / MTP are chosen with env vars: Q4M (model dir), Q4PLE (engram shard), Q4MTP (mtp rt dir or 'none')."""
import json, os, sys
home = os.path.expanduser('~/llm/q4lab')
out, name, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
mdir = os.environ.get('Q4M', f'{home}/models/iq4xs')
ple = os.environ.get('Q4PLE', f'{home}/models/engram/engram-IQ4_NL-shard2.gguf')
mtp = os.environ.get('Q4MTP', f'{home}/models/iq4xs/mtp-rt-iq4nl')
exe = os.environ.get('Q4EXE', f'{home}/strata-pr7774/build-sm75/strata')
trunk = f'{mdir}/qwen4-35b-a3b-trunk40.gguf'
args = ['--pack', f'{mdir}/pack-trunk40', '--native', trunk, '--native-dense-gguf', trunk, '--ple-gguf', ple,
        '--expert-profile', os.environ.get('Q4PROFILE', f'{mdir}/expert-profile-uniform-40x256.bin')]
if mtp != 'none':
    args += ['--mtp', mtp, '--mtp-draft-vocab', f'{mtp}/draft_vocab.bin', '--mtp-hnorm', 'stream']
args += extra
cfg = dict(exe=exe, args=args, cwd=f'{home}/strata-pr7774/terminal', tokenizer=f'{mdir}/pack-trunk40/tokenizer',
           model_name='qwen4-35b-a3b', display_name=name, log=f'{home}/logs/{name}.engine.log', gpu=0, gpus_asked=True,
           host='127.0.0.1', port=8097, open_browser=False, preserve_thinking=False,
           env={'STRATA_NO_ARENA_THP': '1'})
os.makedirs(f'{home}/logs', exist_ok=True)
json.dump(cfg, open(out, 'w'), indent=1)
print(' '.join(args))
