# Lessons learned

Each item is labelled **Measured** (a controlled measurement in this campaign) or **Hypothesis** (a plausible
explanation or extrapolation we did not isolate). The numbers come from [benchmarks/](benchmarks/LEADERBOARD.md).

## The fifteen findings

1. **Native Windows beat WSL2 for this engine.** *Measured.* With the same source and configuration, native Windows
   started in 91 s against 330 s, prefilled 24-46 % faster and decoded as fast or faster. WSL2 reads Windows drives
   through the 9p bridge. That made memory-mapped modes unusable (one never became ready) and needed root for memory
   locking.

2. **Expert residency can matter more than nominal quantization.** *Measured.* On the 16 GB card, GSQ IQ3_XXS kept 79 % of
   its experts on the GPU against 42 % for Q4_K_XL, and decoded 27 % faster at identical settings. On the 22 GB card,
   where IQ4_XS was already 100 % resident, the smaller format gained nothing.

3. **GSQ is excellent on the 16 GB desktop and not on the 22 GB Turing server.** *Measured.*
   - Desktop: 288 / 271 tok/s and 6/6 coding in 28.1 min.
   - Server: 4-12 % slower than IQ4_XS, 2x the KLD, and 52.5 vs 35.7 min on the coding subset.

   *Hypothesis:* the server gap comes from IQ1-IQ3 kernel efficiency on sm_75.

4. **Higher numerical fidelity did not mean better agentic coding.** *Measured, small sample.* With 2.9x the KLD of
   Q4_K_XL, GSQ matched its 6/6 strict passes and finished 34 % faster. Six tasks with one attempt each cannot show a
   general quality equivalence. It does show that KLD alone should not pick an agent model.

5. **BF16 dense weights improve fidelity, but how much depends on the base.** *Measured.*
   - Q6_K experts with BF16 dense: KLD 0.0308 → 0.0236.
   - Q4_K_XL: 0.0422 → 0.0408.
   - IQ4_XS: 0.0551 → 0.0489 (full) or 0.0530 (selective).
   - The dense projections are the largest single fidelity lever: Q8_0 dense alone cost 0.0285.
   - On Turing, without BF16 tensor cores, the cost in speed and residency outweighed the gain.

6. **A read-only SSD-backed Engram is a reasonable memory optimization.** *Measured.* `--ple-io direct` with the Q8_0
   table cost about 6 % decode and saved about 10 GiB of RAM and commit. Zero pagefile writes were recorded in those runs.
   This differs from paging: planned read-only I/O versus eviction under memory pressure.

7. **Sustained paging is unacceptable.** *Measured.* Two model copies on 32 GB swapped about 30 GB in 66 minutes, while
   free memory never dropped below 3.5 GiB, so a level-only guard missed it. Guard swap rates as well as free memory, and
   treat any sustained swap-out as a failed run.

8. **More GPU-resident KV did not speed up sparse-attention decode.** *Measured.* Putting the whole 256K KV in VRAM cut
   PCIe traffic by about 40 % but left decode unchanged, because QSA reads only about 2,048 selected cells per token.
   *Hypothesis:* dense-attention models would behave differently.

9. **MTP depth must match the workload.** *Measured.* On the server, depth 3 was +7 % on short agent turns and 8-16 % slower
   on fresh 106K-213K prompts. Newer MTP weights (2026-12-07) were the biggest single drafting gain: +15-30 %.

10. **Prompt lookup can help or hurt depending on depth and context.** *Measured.*
    - At depth 3 it recovered 4-10 % at long context.
    - At depth 2 it never helped.
    - On the desktop GSQ profile, turning it off raised 29K decode from 202-213 to about 270 tok/s.

11. **Actual populated context matters more than configured context.** *Measured.* `--max-context` allocates capacity.
    Speed, memory and TTFT follow the tokens actually present: TTFT was 2.8 s at 4.3K and 142 s at 213K. The harness's
    target sizes undershoot by up to 19 %. Report actual tokens.

12. **Validate correctness and tool reliability before throughput.** *Measured.*
    - A serving-layer bug returned empty answers after code fences in the reasoning; it was fixed in 0.1.77.
    - An agent-replay "speed record" (297 tok/s) came from a run with zero valid tool calls.
    - A fast engine (Basalt) made a valid tool call on 1 of 10 replay turns.

13. **Production qualification needs more than a successful load.** *Measured.* Every promotion needed: the correctness
    gate, a realistic benchmark at production settings, clean start, stop and memory release, a backup, a rollback line,
    and a live check afterwards (real request, cache reuse, tool call, engine version in the log).

14. **Calculate storage and memory before downloading.** *Measured.*
    - Windows commit, not RAM, blocked Q6_K_XL on a 64 GB desktop.
    - A custom mix needed about 123 GB of disk during preparation.
    - Experiment folders that appeared to total 57 GB freed 33 GB because of hard links.

15. **Compare new engines and quantizations with controlled experiments.** *Measured.*
    - Historical runs mixed engine, drafter and lookup settings; one apparent "Q4_K_XL fails this task" disappeared under
      controlled settings.
    - Change one variable, alternate the order, repeat on noisy machines, and decide with a rule written beforehand.

## Rules of thumb

- Fit the experts first, then fidelity, then drafting (*measured on two GPUs; a hypothesis elsewhere*).
- On Windows, budget **commit** (RAM + page file) and count the GPU allocation against it.
- Keep about 1 GiB of VRAM free on an interactive Windows desktop. Decode collapsed past about 15.5 GB of 16 GB.
- Q8_0 or IQ4_NL Engram, read directly or locked, never mmap on a tight machine. The Engram's precision is about 2-3 % of
  a 4-bit model's error.
- int8 KV by default; q4_0 only beyond 256K; fp8 KV only on GPUs with FP8 hardware.
- One heavy job at a time. Verify release between model-sized jobs.
- Desktop noise is ±15-20 % across sessions: never conclude from one run under 10 %.
- Six coding tasks catch disasters and big speed differences, not small quality differences.

## What we would do differently

- Build the guarded runner (release checks, swap-rate guard, traps) before the first experiment, not after an incident.
- Record every engine default (prompt lookup was silently on) in the run log from day one.
- Run the agent-workload test before tuning synthetic depth tests, because it changed the drafting decision.
