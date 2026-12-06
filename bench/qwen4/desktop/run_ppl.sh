#!/bin/bash
: "${QWEN4_LAB_ROOT:?Set QWEN4_LAB_ROOT to the prepared benchmark directory}"
: "${LLAMA_BUILD:?Set LLAMA_BUILD to the llama.cpp b12977 binary directory}"
cd "$QWEN4_LAB_ROOT/ppl" || exit 1
B=$LLAMA_BUILD
M=${QWEN4_LAB_ROOT}/hf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
COMMON=(-m "$M" -f "$QWEN4_LAB_ROOT/ppl/mix_small.txt" -c 512 --chunks 64 -ngl 99 -fa on -ot 'per_layer_token_embd=CPU,blk\.(1[6-9]|[23][0-9])\.ffn_.*_exps=CPU' -b 512 -ub 512)
echo "=== base: engram Q8_0 $(date +%T)"
"$B/llama-perplexity.exe" "${COMMON[@]}" --ple "$QWEN4_LAB_ROOT/hf/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" --kl-divergence-base kld_base_q8.bin > ppl_q8.log 2>&1
grep -E "Final estimate|CUDA error|failed" ppl_q8.log | tail -3
echo "=== engram IQ4_NL (the quant's own shard 2) vs Q8_0 base $(date +%T)"
"$B/llama-perplexity.exe" "${COMMON[@]}" --kl-divergence-base kld_base_q8.bin --kl-divergence > ppl_iq4nl.log 2>&1
grep -E "Final estimate|Mean +KLD|Same top|RMS|CUDA error|failed" ppl_iq4nl.log | tail -8
ls -la kld_base_q8.bin
echo PPL_DONE
