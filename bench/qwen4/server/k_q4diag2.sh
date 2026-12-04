#!/bin/bash
# Hypothesis test: llama.cpp Qwen4 decode is limited by page faults on the mmap'd engram (PLE) table, not by depth.
B=$HOME/llm/llama.cpp-b12977/build/bin; M=$HOME/llm/qwen4/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
W=$HOME/llm/q4lab/diag; export LD_LIBRARY_PATH=$B
rd(){ awk '$3=="sda"{print $6}' /proc/diskstats; }
run(){ label=$1; shift
  echo "=== $label $(date +%T) :: $*"
  free -g | awk 'NR==2{print "  before: ram used/free/cache GiB:",$3,$4,$6}'
  s0=$(rd)
  /usr/bin/time -v $B/llama-bench -m $M -ngl 99 -fa 1 -ot per_layer_token_embd=CPU -p 0 -n 64 -r 2 -ctk q8_0 -ctv q8_0 -o md "$@" > $W/$label.out 2> $W/$label.time
  s1=$(rd)
  grep -E "^\| qwen" $W/$label.out | awk -F'|' '{print "  "$(NF-2)" "$(NF-1)}'
  grep -E "error|failed" $W/$label.out $W/$label.time | head -2
  grep -E "Major|Maximum resident|Elapsed" $W/$label.time | sed 's/^\s*/  /'
  echo "  disk read during run: $(( (s1-s0)*512/1048576 )) MiB"
}
sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches > /dev/null && echo "page cache dropped"
run mmap-cold-d0     -lm mmap -d 0
run mmap-warm-d0     -lm mmap -d 0
run ram-depth        -lm none -d 0,8192,32768,65536
echo DIAG2_DONE
