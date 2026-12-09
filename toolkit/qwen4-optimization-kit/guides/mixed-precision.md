# Mixed precision: custom Q6 experts + BF16 dense, selective BF16

## Idea

The routed experts are most of the bytes but only 8 of 256 are read per token. The dense projections are small but read
on every token and dominate fidelity (see [model-selection.md](model-selection.md)). GGUF stores each tensor
independently, so you can keep one file's experts and take its dense projections from a higher-precision file, at the
same shapes.

## The tested desktop mix: "MIX-Q6E-BF16D"

| | |
|---|---|
| Base | Unsloth UD-Q6_K_XL shard 1 (Q6_K experts; dense at Q8_0) |
| Donor | Unsloth UD-Q8_K_XL shard 1 (Q8_0 experts; dense at BF16), read with HTTP range requests, so no 40 GB download |
| Replaced | the **300** per-layer tensors that are Q8_0 in the base and BF16 in the donor: `attn_q/k/v/output`, merged `attn_qkv_gate`, GDN `ssm_out`, shared expert `ffn_{gate,up,down}_shexp`, hyper-connection `hc_{attn,ffn}_up` |
| Kept from base | routed experts, router, norms, token embedding, output head, MTP block |
| Result | 29.73 GiB shard (+1.37 GiB); KLD **0.0236**, top-1 **94.33 %** (Q6_K_XL alone: 0.0308 / 93.43 %; Q8_0 everything: 0.0285) |

The effects are not additive: Q6_K experts with BF16 dense cost about 0.024 KLD, Q8_0 dense with Q8_0 experts about 0.029,
and both together 0.031. On the same corpus, the mix is the closest-to-reference weight set that fit the desktop.

### Recipe

`scripts/conversion/convert_qwen4.py --model mixq6 --run` performs these steps. Manually:

```bash
REV=85a51187d937d87d799be9a10fa30732ee31432c
DONOR="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$REV/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
TAKE='\.(attn_(q|k|v|output|qkv_gate)|ssm_out|ffn_(gate|up|down)_shexp|hc_(attn|ffn)_up)\.weight$'
python scripts/conversion/mix_gguf.py --base "$Q6_SHARD1" --donor "$DONOR" --out mix-00001-of-00002.gguf \
       --take "$TAKE" --expected-replacements 300 --manifest mix-provenance.json
python "$STRATA_TERMINAL/tools/qwen4_split_gguf.py" --gguf mix-00001-of-00002.gguf --out qwen4-35b-a3b-trunk40.gguf
python "$STRATA_TERMINAL/tools/iq_pack.py" --gguf qwen4-35b-a3b-trunk40.gguf --out pack-trunk40 --compat-bf16
```

`mix_gguf.py` checks shapes, complete range responses and the expected replacement count. It writes a per-tensor
provenance manifest (donor range, type, SHA256) and copies the base's metadata byte for byte. Use the Q8_0 Engram (shard 2
of Q6_K_XL and Q8_K_XL, the same file).

Peak disk: Q6_K_XL shard 1 (30.5 GB) + mixed shard (31.9 GB) + trunk (31.0 GB) + pack (3.6 GB) + Engram (21.8 GB), about
120 GB. Afterwards only the trunk, pack and Engram are needed (about 57 GB).

### Runtime cost

Strata keeps the BF16 dense in its pack arena (3.37 GiB of VRAM) and also creates native copies for verification. The mix
left only 2,257-2,509 expert slots on the 16 GB GPU (22-25 %). Decode: 142-152 tok/s, against 162 for plain Q6_K_XL and
about 200 for Q4_K_XL at the time (Strata 0.1.74, older MTP). This is fidelity bought with speed.

## Selective BF16 on Turing (server)

The 2080 Ti has no BF16 tensor cores; BF16 tensors run through FP16 paths (`STRATA_BF16_TC=1` enables the FP16
tensor-core prefill path). FP16 has a smaller exponent range and the runtime can clamp outliers, so stored BF16 precision
is not fully realized.

| Server variant (UD-IQ4_XS base) | Expert slots on GPU | KLD | Decode 106K |
|---|---|---|---|
| Stock IQ4_XS | 10,240 | 0.0551 | ~105 |
| Full BF16 dense (250 projections) | 8,491 | 0.0489 | slower at long depth (fewer resident experts) |
| **Selective BF16** (160 QSA/shared projections upgraded; 90 GDN kept quantized) | 9,858 | 0.0530 | 101.7 |

Selective BF16 recovered most of the KLD gain while keeping almost all experts resident. In the later identical-settings
comparison it was slowest at long context (130 / 116 / 106 / 95 tok/s at 4.3K-213K) with no memory advantage, so it was
not adopted. The recipe (`build_native_dense.py`, `selective_server_pack.py`) is included for experimentation. It needs
llama.cpp's `gguf-py` and NumPy.

## Lessons

- Upgrade the **dense** projections first: they are small and carry most of the fidelity.
- Check that the expert cache does not shrink. Precision that costs residency often costs more speed than it is worth.
- On GPUs without BF16 tensor cores, prefer Q8_0 dense over BF16.
- Keep a provenance manifest (donor revision, ranges, hashes) for every mixed file.
- The fidelity gain did not show up in our six-task coding subset (6/6 for the Q6 mix, GSQ and Q4_K_XL alike), so judge it
  on the work you care about.
