#!/usr/bin/env python3
"""Cut a chunk subset of a llama.cpp KLD base file (same layout runtime_kld.py reads: '_logits_', n_ctx, n_vocab, n_chunk,
the tokens of every chunk, then per chunk n_ctx-1-n_ctx/2 rows of nv uint16). Used to rebuild the server's 16-chunk
reference (chunks 0,4,...,60 of the 64-chunk UD-Q8_K_XL + Q8_0 Engram base), which was removed after the 2026-12-08 campaign.

  python cut_kld_base.py BASE OUT 0,4,8,...,60
"""
import struct, sys
import numpy as np

base, out, chunks = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')]
f = open(base, 'rb')
assert f.read(8) == b'_logits_'
n_ctx, = struct.unpack('<I', f.read(4)); n_vocab, n_chunk = struct.unpack('<ii', f.read(8))
tokens = np.frombuffer(f.read(4 * n_ctx * n_chunk), dtype=np.int32).reshape(n_chunk, n_ctx)
nv = 2 * ((n_vocab + 1) // 2) + 4; rows = n_ctx - 1 - n_ctx // 2; hdr = f.tell(); block = rows * nv * 2
with open(out, 'wb') as o:
    o.write(b'_logits_'); o.write(struct.pack('<I', n_ctx)); o.write(struct.pack('<ii', n_vocab, len(chunks)))
    o.write(np.ascontiguousarray(tokens[chunks]).tobytes())
    for c in chunks:
        f.seek(hdr + c * block); b = f.read(block); assert len(b) == block; o.write(b)
print(f'{out}: {len(chunks)} of {n_chunk} chunks, n_ctx {n_ctx}, n_vocab {n_vocab}, {hdr + 0 and (12 + 8 + 4 * n_ctx * len(chunks) + block * len(chunks))} bytes')
