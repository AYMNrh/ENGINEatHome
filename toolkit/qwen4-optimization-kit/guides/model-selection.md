# Model selection and quantization

## GGUF quantization formats

| Family | Formats | How it works | Typical use |
|---|---|---|---|
| Legacy | Q4_0, Q5_0, Q8_0 | blocks of 32 weights with one scale | Q8_0 is close to lossless; Q4_0 is simple and fast but coarse |
| K-quants | Q2_K-Q6_K | 256-weight super-blocks with nested scales; good quality per bit | Q4_K/Q5_K/Q6_K mixes, Unsloth "UD-*_XL" dynamic mixes |
| I-quants | IQ1_S, IQ1_M, IQ2_XXS-IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL | lattice/codebook quantization with importance weighting; better quality at 1-4 bits | very low-bit experts; IQ4_XS/IQ4_NL as compact 4-bit |
| Float | F16, BF16, F32 | unquantized | references, small sensitive tensors (norms, routers) |
| FP4 | NVFP4, MXFP4 | hardware 4-bit floats (Blackwell tensor cores) | Basalt's NVFP4 pack |

Bits per weight are only part of the story. Decode speed depends on how efficiently your GPU's kernels dequantize each
format. In our data IQ4_XS outran the smaller IQ1-IQ3 GSQ formats on Turing, while on Blackwell the smaller GSQ experts won
through residency.

## Unsloth "UD" dynamic quants

Unsloth's `UD-*` GGUFs quantize tensors unevenly: routed experts at the nominal level (IQ4_XS, Q4_K/Q5_K, Q6_K...), with
more sensitive dense projections at Q8_0 or BF16. Their *shard 2* is the Engram table: IQ4_NL in the IQ4_XS/Q4_K_XL
repositories and Q8_0 in Q6_K_XL/Q8_K_XL. These are byte-identical across repositories, so download each table once.

## GSQ-RCO (ISTA-DASLab)

GSQ is a low-bit quantization method. **RCO** is a search that assigns a precision to each tensor (here per layer and per
projection) to minimize error for a size budget. The IQ3_XXS file mixes IQ1_M-IQ3_S for gate/up and IQ2_XXS-IQ3_S for
down experts across layers. Its experts take 11.3 GiB, against 16.25 for IQ4_XS and 19.9 for Q4_K_XL.

We verified that Strata's conversion keeps the published allocation exactly: 911/911 tensor types match, the trunk view
is byte-identical, and no RCO-chosen expert is re-quantized (`scripts/conversion/format_check.py`). Convert other
quantizations the same way and check them.

## Routed experts vs shared and dense parts

| Part | Size | Read per token | Precision lever |
|---|---|---|---|
| Routed experts (`*_exps`) | 11-24 GiB | 8 of 256 per layer | dominant for **size and residency** |
| Dense: attention/QSA, GDN projections, shared expert, hyper-connections | 1.0-3.4 GiB | all, every token | dominant for **fidelity** |
| Router, norms, embeddings, head | small | all | keep high precision |
| Engram table | 10.7-38 GiB | a few rows per token | about 2-3 % of the error at 4-bit |

In our decomposition, against a Q8_0-experts + BF16-dense reference:

- moving the dense parts to Q8_0 cost KLD 0.0285;
- additionally moving the experts to Q6_K cost only +0.0023;
- the Q4/Q5 experts of Q4_K_XL cost +0.0125.

The dense projections were therefore the largest single fidelity lever. They are small, which is why the
custom mix (Q6_K experts + BF16 dense) is so efficient. See [mixed-precision.md](mixed-precision.md).

## Measured fidelity (llama.cpp KLD vs UD-Q8_K_XL + Q8_0 Engram, 64 x 512 tokens)

| Weights (+ Engram) | Mean KLD | Top-1 agreement | Notes |
|---|---|---|---|
| **Custom Q6_K experts + BF16 dense + Q8_0** | **0.0236** | **94.33 %** | best measured |
| Q8_0 (everything) | 0.0285 | 93.44 % | dense at Q8_0 |
| UD-Q6_K_XL + Q8_0 | 0.0308 | 93.43 % | |
| UD-Q4_K_XL + Q8_0 | 0.0410 | 92.47 % | |
| UD-Q4_K_XL + IQ4_NL | 0.0422 | 92.25 % | Engram precision about 3 % of the error |
| Server IQ4_XS + selective BF16 | 0.0530 | 91.45 % | |
| UD-IQ4_XS + IQ4_NL | 0.0551 | 91.01 % | server production |
| Basalt NVFP4 (Q6_K dense) | 0.0662 | 90.06 % | fastest, lowest fidelity |
| GSQ-RCO IQ3_S + IQ4_NL | 0.0929 | 88.1 % | runtime KLD, 16 chunks |
| GSQ-RCO IQ3_XXS + Q8_0 | 0.1180 | 87.05 % | desktop production |
| GSQ-RCO IQ3_XXS + IQ4_NL | 0.1202 | 87.07 % | |

Perplexity ratios were all between 0.998 and 1.013. **Perplexity could not separate these weights; KLD and top-1 could.**

## KLD is not intelligence

Under identical settings on the desktop:

| | UD-Q4_K_XL | GSQ IQ3_XXS |
|---|---|---|
| KLD / top-1 | 0.041 / 92.5 % | 0.118 / 87.0 % |
| Six SWE-bench Verified tasks, strict | 6/6 | 6/6 |
| Total time | 42.6 min | **28.1 min (-34 %)** |

KLD measures how closely the next-token distribution matches a reference on a fixed corpus. It is useful for catching
broken conversions and ranking formats. It does not predict whether an agent solves a task. Faster decoding means more
attempts and more verification per minute, and a small fidelity loss may not matter for tool-driven work. Six tasks with
one attempt each is a small sample, so validate on your own workload.

## Why a lower-bit model can be faster on one GPU and slower on another

| Effect | 16 GB Blackwell desktop | 22 GB Turing server |
|---|---|---|
| Residency | GSQ experts fit 79 %, Q4_K_XL 42%: **GSQ much faster** | IQ4_XS already 100 % resident: no gain |
| Kernel speed per format | modern GPU, IQ formats fast | IQ1-IQ3 kernels slower than IQ4_XS on sm_75 |
| Result at identical settings | GSQ +27 % decode | GSQ -4 to -12 % decode |

## Why the highest nominal precision is not always best

- Higher precision means larger experts, less residency and more PCIe traffic. Q6_K_XL did not fit the desktop's commit
  budget at all; the custom mix fit only on a dedicated machine.
- Full BF16 dense on the server cost expert cache slots (8,491 vs 10,240) and long-context decode, for a modest KLD gain.
- Turing has no BF16 tensor cores. BF16 weights ran through FP16 paths (`STRATA_BF16_TC=1`), so the precision gain is partly
  lost to FP16's smaller exponent range.
- The coding subset showed no measurable benefit from higher fidelity. Measure fidelity, but decide with workload tests.

## How to choose

1. List the candidate formats. For each, compute expert size and resident fraction (`feasibility.py`).
2. Drop candidates that do not fit RAM/commit with 2 GiB of headroom, or disk during conversion.
3. Prefer the highest-fidelity candidate that is fully resident or nearly so. If none is, prefer the one with the best
   residency and test whether its fidelity is acceptable for your work.
4. Validate correctness and tool calls, then run a short workload test. Promote only on measured evidence.
