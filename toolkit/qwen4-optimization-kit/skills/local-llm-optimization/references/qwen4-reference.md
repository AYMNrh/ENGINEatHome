# Qwen4-35B-A3B reference (for the local-llm-optimization skill)

## Architecture (from GGUF headers)

- 40 layers = 10 × (3 Gated DeltaNet recurrent layers + 1 QSA sparse-attention layer); only the 10 QSA layers keep KV.
- 256 routed experts per layer, top-8 active, + 1 shared expert; hidden 2048; ~3B active of 35B nominal (GGUF tools show
  ~56B entries because they count the Engram table).
- QSA: 16 Q heads, 2 KV heads × 256; indexer 4 heads × 128; each token attends to a selected budget of 2,048 positions →
  decode nearly flat with context (in an engine that implements it sparsely).
- Engram (`per_layer_token_embd`): 128 × 160,003,584; separate GGUF shard 2 in Unsloth builds; IQ4_NL 10.73 GiB,
  Q5_1 14.30, Q8_0 20.27, BF16 38.1.
- Built-in MTP block `blk.40` (next-token predictor) for speculative decoding.
- Native context 1,048,576 (`--yarn-orig-ctx 1048576`).

| Shard 1 | Routed experts | Dense | MTP | File |
|---|---|---|---|---|
| UD-IQ3_XXS | 13.20 GiB | 2.37 | 0.45 | 16.02 GiB |
| GSQ-RCO IQ3_XXS | 11.3 | ~2.4 | in file | 14.47 GiB |
| GSQ-RCO IQ3_S | ~12.2 | ~2.4 | in file | 15.47 GiB |
| UD-IQ4_XS | 16.25 | 2.30 | 0.55 | 19.10 GiB |
| UD-Q4_K_XL | 19.92 | 2.54 | 0.55 | 23.01 GiB |
| UD-Q6_K | 23.55 | 2.79 | 0.85 | 27.17 GiB |

## Strata (Niko1221/Strata, release v0.2.29 = engine 0.1.77) essentials

| Flag | Meaning |
|---|---|
| `--pack DIR` / `--native TRUNK` / `--native-dense-gguf TRUNK` | converted model (pack + trunk view; experts are read from the trunk) |
| `--ple-gguf FILE --ple-io ram|mmap|direct` | Engram table and its placement (locked RAM / OS cache / read-only SSD) |
| `--expert-profile FILE --expert-cache auto` | expert ranking + GPU expert cache sized from free VRAM |
| `--resident-experts` | host keeps only the experts the GPU does not cache (Linux server); default = full pinned arena |
| `--mtp DIR --mtp-draft-vocab FILE --mtp-hnorm stream --mtp-q4 all` | MTP drafter (compact pack) |
| `--spec N` | verify window **including the anchor**: depth = N − 1 (`--spec 3` = depth 2) |
| `--suffix-draft N` | prompt lookup (default 3 in 0.1.77; 0 = off) |
| `--kv int8|q4_0|fp16|fp8|k8v4` | KV precision |
| `--kv-resident N` | KV cells per QSA layer kept on the GPU (rest pinned in RAM); 0 = all on GPU |
| `--max-context N` | allocated capacity (not populated context) |
| `--prefill N | auto:N` | prefill chunk |
| `--vram-reserve-mib N` | VRAM left free for others |
| `--conversation-cache-mib N` | RAM to park additional conversations' KV |
| `--stats` | per-request engine statistics in the log |
| env `STRATA_BF16_TC=1` | FP16 tensor-core path for BF16 projections (needed for BF16 packs on Turing) |
| env `STRATA_NO_ARENA_THP=1` | used in every validated config |

Serving layer: `python <terminal>/serve/server.py --engine strata --config <json> --host 127.0.0.1 --port P --tokenizer
<pack>/tokenizer` (OpenAI API: `/v1/chat/completions`, `/v1/models`, `/health`). Conversion: `terminal/tools/
qwen4_split_gguf.py` (trunk view), `iq_pack.py --compat-bf16` (pack), `qwen4_mtp_rt.py --experts iq4_nl` (MTP pack),
`make_profile.py --n-layer 40 --n-expert 256` (uniform profile), `draft_vocab.py`.

## Validated configurations (decode tok/s on fresh prompts, thinking off)

| Machine | Config | 4.3K | 29K | 106K | 213K | Agent | Quality |
|---|---|---|---|---|---|---|---|
| 5070 Ti 16 GB / 64 GB, Windows | **GSQ IQ3_XXS**, 0.1.77, MTP 1207 d2, lookup off, Q8_0 Engram direct, int8 KV | 288 | 270-271 | | | 266 (real agent) | KLD 0.118 |
| same | UD-Q4_K_XL, same settings | 207 | 203-204 | | | 216 (real agent) | KLD 0.041 |
| same | custom Q6 experts + BF16 dense (0.1.74, old MTP) | 148.8 | 151.5 | 143.4 | | 175 | KLD 0.0236 |
| 2080 Ti 22 GB / 32 GB, Linux, 175 W | **UD-IQ4_XS**, 0.1.77, MTP 1207 d3, lookup on, IQ4_NL Engram locked, int8 KV | 137.2 | 128.4 | 101.8 | 101.2 | 172 (replay) | KLD 0.055 |
| same | depth 2, lookup off (long-document alternative) | 147.9 | 133.2 | 112.3 | 108.7 | 160.5 | |
| same | 1M profile, q4_0 KV (0.1.77) | 113.6 | 105.4 | 94.2 | 88.6 | | 76.4 at 979,629 tokens |

Coding (six frozen SWE-bench Verified tasks, one attempt, strict): desktop GSQ 6/6 in 28.1 min vs Q4_K_XL 6/6 in 42.6
min (identical settings); server IQ4_XS 5/6 in 35.7 min vs GSQ 6/6 in 52.5 min (identical settings).

## Things that did not help (measured)

- GSQ on the 22 GB Turing card (already fully resident; slower IQ1-IQ3 kernels).
- Whole KV in VRAM on the 2080 Ti (sparse attention reads ~2K cells; no decode gain).
- `--prefill auto:16384` (+20-31 % prefill, but experts displaced, decode down).
- fp8 KV on Turing; DFlash2 vs MTP; MTP depth 4; full BF16 dense on the server; Q6_K_XL on the 64 GB Windows desktop
  (commit-limited); WSL2 for serving; Basalt NVFP4 for agents (1/10 valid tool calls in replay).
