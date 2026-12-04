#!/bin/bash
# Diagnose llama.cpp b12977 Qwen4 decode-vs-depth on the 2080 Ti (175 W). UD-IQ3_XXS, engram on CPU.
B=$HOME/llm/llama.cpp-b12977/build/bin; M=$HOME/llm/qwen4/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
W=$HOME/llm/q4lab/diag; mkdir -p $W; export LD_LIBRARY_PATH=$B
BASE="-m $M -ngl 99 -fa 1 -ot per_layer_token_embd=CPU -p 0 -n 64 -r 2 -o md"
echo "=== A: decode vs depth, q8_0 KV $(date +%T)"
$B/llama-bench $BASE -ctk q8_0 -ctv q8_0 -d 0,4096,16384,32768,65536 2>&1 | grep -E "^\|" 
echo "=== B: decode vs depth, f16 KV $(date +%T)"
$B/llama-bench $BASE -ctk f16 -ctv f16 -d 0,16384,32768 2>&1 | grep -E "^\|"
for d in 0 32768; do
  echo "=== C: nsys at depth $d $(date +%T)"
  nsys profile -o $W/prof-d$d --force-overwrite true -t cuda,osrt --cuda-memory-usage=false \
    $B/llama-bench -m $M -ngl 99 -fa 1 -ot per_layer_token_embd=CPU -p 0 -n 48 -r 1 -ctk q8_0 -ctv q8_0 -d $d -o md > $W/nsys-d$d.out 2>&1
  grep -E "^\|" $W/nsys-d$d.out | tail -1
  nsys stats -q --report cuda_gpu_kern_sum --format csv -o $W/kern-d$d $W/prof-d$d.nsys-rep > /dev/null 2>&1
  nsys stats -q --report cuda_api_sum --format csv -o $W/api-d$d $W/prof-d$d.nsys-rep > /dev/null 2>&1
  nsys stats -q --report cuda_gpu_mem_time_sum --format csv -o $W/mem-d$d $W/prof-d$d.nsys-rep > /dev/null 2>&1
  ls $W | grep "d$d" | tr '\n' ' '; echo
done
echo DIAG_DONE
