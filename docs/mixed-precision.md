# Mixed-precision Qwen4 weights

[Model cards](models/README.md) · [Fidelity leaderboard](leaderboard.md#distribution-fidelity) · [Benchmark reproduction](qwen4-reproduction.md) · [Conversion scripts](../bench/qwen4/recipes)

Qwen4's routed experts and dense projections occupy different parts of the inference path. The router selects a small subset of expert slices per token. Attention, GDN and shared projections run across tokens. GGUF stores them as independent tensors, so we kept the expert payload and replaced selected dense tensors at their original shapes. That isolates a useful design choice. It does not imply the effects on logits are additive or that denser weights always improve downstream task scores.

## Tensor selection and provenance

The donor is Unsloth's **UD-Q8_K_XL**, with Q8_0 experts and BF16 projections. We compared the base and donor headers by tensor name, shape and GGUF type. The original layout exposed **300 BF16 replacements** across QSA `attn_q/k/v/output`, GDN `attn_qkv_gate` and `ssm_out`, `ffn_*_shexp`, and `hc_{attn,ffn}_up`. Strata splits the merged GDN projections into separate QKV and gate tensors, accounting for the desktop split-trunk manifest's **330** rows. Routed experts (`*_exps`), routing weights, norms, embeddings, output head, other dense tensors and MTP weights stayed with the base. The Engram is a separate shard and can be evaluated independently.

The converter can read remote headers and byte ranges of the selected tensors from a pinned Hugging Face URL, or read the same donor locally. It checks matching shapes, complete range responses and expected replacement count, then wraps unchanged payloads and source bytes in a new indexed GGUF. The optional JSON manifest records the donor range, shape, type and SHA256 for each replacement. Keep the donor revision, Hugging Face LFS SHA256 and per-tensor manifest together. Range reads trust the pinned upstream metadata and TLS. Independently verifying the whole donor's LFS checksum requires the full shard. The campaign reused an existing donor where available and did not need a second reference download for the targeted mixes.

Example for assembling the tested Q6 checkpoint. These are preparation commands for a fresh lab, not a requirement to download again if the artifacts are already present.

```sh
export REV=85a51187d937d87d799be9a10fa30732ee31432c
export REPO=unsloth/Qwen4-35B-A3B-GGUF
export DONOR="https://huggingface.co/$REPO/resolve/$REV/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
hf download "$REPO" --revision "$REV" UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf --local-dir "$INPUT"
sha256sum "$INPUT"/UD-Q6_K_XL/*.gguf
export TAKE='\.(attn_(q|k|v|output|qkv_gate)|ssm_out|ffn_(gate|up|down)_shexp|hc_(attn|ffn)_up)\.weight$'
python bench/qwen4/recipes/mix_gguf.py --base "$INPUT/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf" \
  --donor "$DONOR" --out "$MIX_SHARD1" --take "$TAKE" --expected-replacements 300 --manifest "$PROVENANCE"
python "$STRATA_TERMINAL/tools/qwen4_split_gguf.py" --gguf "$MIX_SHARD1" --out "$MIX_TRUNK"
python "$STRATA_TERMINAL/tools/iq_pack.py" --gguf "$MIX_TRUNK" --out "$MIX_PACK" --compat-bf16
```

Compare both output hashes from `sha256sum` with the [Q6 source card](models/desktop-q6kxl.md). `MIX_SHARD1` and its matching shard 2 use the GGUF split filename convention. Keep the original Q8_0 Engram for the fidelity profile. Link a separate IQ4_NL shard 2 when evaluating that specific variant. The exact desktop Q4 benchmark assembled the already-split trunk with the same tensor groups and matched the extra 30 separate `attn_qkv`/`attn_gate` rows. To reproduce that ordering, split the donor first or include `qkv|gate` in the attention group when using two split inputs, and set `--expected-replacements 330`. [Reverse layout helper](../bench/qwen4/recipes/to_llama.py) rejoins these tested splits for llama.cpp scoring and leaves out the isolated MTP block.

### Server packing without a second expert trunk

Build the full IQ4_XS mix from **UD-IQ4_XS shard 1** using the same merged-layout regex and the same donor, then split and run `iq_pack.py --compat-bf16`. The original expert GGUF, IQ4_NL Engram, MTP pack, and embedding/head are reused. The pack's `native_experts.txt` stores offsets into the file passed to `--native`. Use the original production table when reusing the original trunk. The server used the inherited **3.37 GiB canonical mixed pack**, which includes original non-expert pack tensors along with replacement bytes. This was the transferred artifact. The native-dense file and the selective pack were constructed on the server from local inputs.

```sh
# BASE points to the original production model. MIX is a separate benchmark directory.
# MIX/pack-trunk40 came from packing the full mixed trunk in the preceding step.
cp "$BASE/pack-trunk40/native_experts.txt" "$MIX/pack-trunk40/native_experts.txt"
PYTHONPATH="$LLAMA_CPP/gguf-py" python bench/qwen4/recipes/build_native_dense.py "$BASE" "$MIX"
PYTHONPATH="$LLAMA_CPP/gguf-py" python bench/qwen4/recipes/selective_server_pack.py "$BASE" "$MIX"
python -m bench.qwen4.recipes.prepare_strata B3-iq4xs-selective-bf16 --root "$HOME/llm" --output qwen4-selective.runtime.json
```

`BASE` is the tested `models/qwen4-35b-a3b-iq4xs` layout. `MIX` is `models/qwen4-35b-a3b-iq4xs-bf16`. Both helpers use the local llama.cpp `gguf` Python library and NumPy. The full helper reads the canonical pack's BF16 rows to construct the required 250-projection native-dense file. The selective pack retains 90 original quantized GDN projections, upgrades 160 native QSA/shared projections, and takes the already-canonical HC changes from the full pack. Its native-dense file combines those original and upgraded projections. It hard-links the unchanged expert index and symlinks the existing tokenizer. The original expert trunk stays in `--native`. `--native-dense-gguf` points at the matching dense file.

Reusing the original quantized dense file with the full pack failed on an incompatible tensor. An empty dense list let the engine reach startup but could not verify the decode windows. Verification creates Q8_0 native copies for matching BF16 projections in this Strata build. That increases VRAM and makes the runtime's numerical behavior different from the standalone llama.cpp stored-weight quality evaluation. Turing lacks BF16 tensor cores, so B3/B4 opted into `STRATA_BF16_TC=1` for the FP16 tensor-core prefill path. The stored source weights remain BF16. FP16 has a smaller exponent range and the runtime can clamp finite values outside that range. The run did not independently test every conversion error.

### Memory and storage

The Q6 mixed llama.cpp shard was about **29.7 GiB** before splitting, the Q4 mixed trunk **23.8 GiB**, and the temporary full IQ4_XS mixed shard **20.8 GiB**. A full reference also needs the roughly 37.7 GiB Q8_K_XL original shard, a 20.3 GiB Q8_0 Engram and a 7.55 GiB logit file. Staging and converting may temporarily require the base, mixed file, split trunk and canonical pack at once. The server avoided another roughly 18.6 GiB expert trunk. It retained the 3.37 GiB full pack and 2.63 GiB native-dense file, and about 1.50 + 1.48 GiB for the selective pack and dense file. Hard links share storage only within one filesystem. Remove temporary artifacts after verifying outputs and preserving any required source. Model files, logit blobs and runtime binaries are outside Git.

The runtime may lock an Engram in RAM, mmap it through the OS file cache, or read rows directly from a read-only SSD file. Direct reads have an explicit I/O cost, but they avoid allocating the entire table in pinned RAM. Pagefile or swap I/O is host memory pressure and can also evict unrelated working sets. Separate startup reads, the runtime's named expert or Engram tier, and OS swap counters. On this desktop WDDM charges substantial GPU allocations to system commit. A resident complement helped the Q4 BF16 run fit its RAM Engram. The Q6 retry reached 99.7 GiB of commit and failed before a valid benchmark point.

## Quality protocol and limits

The quality reference is **UD-Q8_K_XL + Q8_0 Engram**, not full BF16 weights. Build the corpus with the included deterministic script using WikiText-2 raw test text and Basalt `fe03cb21` Python, C++ and technical Markdown. Do not copy the dataset or source excerpts into the repository. The logit capture scored 64 chunks of 512, using rows from the latter half and 16,320 scored tokens.

```sh
python bench/qwen4/recipes/make_corpus.py "$WIKITEXT_TEST" "$BASALT_CHECKOUT" "$CORPUS_FILE"
export PLACEMENT='per_layer_token_embd=CPU,blk\.40\..*=CPU,blk\.([89]|[1-3][0-9])\.ffn_.*_exps=CPU'
llama-perplexity -m "$REFERENCE_SHARD1" -f "$CORPUS_FILE" -c 512 --chunks 64 -ngl 99 -fa on -ot "$PLACEMENT" -b 512 -ub 512 --kl-divergence-base "$LOGIT_REFERENCE"
llama-perplexity -m "$CANDIDATE_SHARD1" -f "$CORPUS_FILE" -c 512 --chunks 64 -ngl 99 -fa on -ot "$PLACEMENT" -b 512 -ub 512 --kl-divergence-base "$LOGIT_REFERENCE" --kl-divergence
```

Use llama.cpp b12977 (`1579b0254`). Engine or GPU storage may require the placement cutoffs used in the original logs: layers 16–39 on CPU for Q4 and layers 14–39 for IQ4. The placement control on the same weights measured zero KLD to logged precision. Basalt's result used its separate `basalt-bench` decode path with `--kld 64 --kld-base "$LOGIT_REFERENCE"` and verification width `T=3`. The measures compare distributions, top-1 agreement, and perplexity on this corpus. They do not predict intelligence, long-context correctness, or exact quality under Strata's separate backend.

Q8_0 dense with Q8_0 experts yielded KLD 0.028532. Q6_K experts with selected BF16 dense and Q8_0 Engram yielded 0.023606. Q6_K_XL with stock dense yielded 0.030800 on the same reference. The effect was smaller for Q4 and IQ4. The desktop Q4 BF16 mix lowered KLD from 0.042244 to 0.040822 with a negligible top-1 change. Full server BF16 yielded 0.048911 versus 0.055053 for stock IQ4_XS, but its smaller expert cache cost long-depth decode. Selective BF16 improved the KLD to 0.052969 and sustained 101.7 tok/s at 105.8K. Expert, dense, and Engram errors interact. These are single corpus comparisons and a small set of placements.

## Attribution

Model cards link to the original Hugging Face repositories, file hashes and license metadata. The published Qwen4 GGUF and Basalt model pack list Apache-2.0. Use the matching engine release and follow its repository license for binaries and source. The scripts rebuild local derived artifacts from upstream inputs. This repository distributes the recipes and measurements.
