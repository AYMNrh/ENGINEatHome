"""Interleaved quality corpus: ~2 KB blocks rotating wikitext-2 test / Python / C++ / technical Markdown (deterministic)."""
import argparse
import glob
import random
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('wikitext_test', type=Path)
parser.add_argument('basalt_checkout', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
random.seed(7)
def blocks(text, n=2000):
    out, i = [], 0
    while i + n <= len(text):
        j = text.find('\n', i + n)          # end on a line break
        j = len(text) if j < 0 else j
        out.append(text[i:j].strip('\n')); i = j + 1
    return out
def load(pattern, limit):
    files = sorted(glob.glob(pattern, recursive=True)); random.shuffle(files); txt = ''
    for f in files:
        try: t = Path(f).read_text(encoding='utf-8')
        except (OSError, UnicodeError): continue
        if len(t) > 3000: txt += t + '\n'
        if len(txt) > limit: break
    return txt
B = args.basalt_checkout.as_posix().rstrip('/') + '/'
wiki = args.wikitext_test.read_text(encoding='utf-8')
src = {'wiki': blocks(wiki[50000:], 2000), 'py': blocks(load(B + 'serve/**/*.py', 200000)), 'cpp': blocks(load(B + 'src/**/*.cpp', 200000)),
       'md': blocks(load(B + 'docs/**/*.md', 200000))}
out = []
for k in range(40):
    for name in ('wiki', 'py', 'cpp', 'md'):
        if k < len(src[name]): out.append(src[name][k])
args.output.write_text('\n\n'.join(out) + '\n', encoding='utf-8', newline='\n')
print({k: len(v) for k, v in src.items()}, 'blocks used', len(out), 'chars', sum(map(len, out)))
