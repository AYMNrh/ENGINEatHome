# Incident log: mistakes made, symptoms, prevention

| Incident | Symptom | Prevention |
|---|---|---|
| Engram not locked: a script upload overwrote the line that raised memlock | "PLE table loaded (not locked)" in the log; 1M runs with 15-78K major faults; numbers had to be re-measured | runners refuse to start unless `ulimit -l` = unlimited; grep the engine log for "not locked" |
| 1M context with KV in VRAM | expert cache fell 8,596 → 2,523 slots, RAM complement 12 GiB, swap; stopped by hand | estimate before loading; `--kv-resident 20480` + q4_0 KV at 1M; memory watchdog |
| Two model copies (KLD + server) | 30 GB swapped in 66 min | see `case-study-kld-swap.md` |
| Wrong server measured | a wrapper shell kept the previous model on the port; one "baseline" measured the same model twice | `exec` the server, PID files, refuse occupied ports, verify `/v1/models` and engine log before measuring |
| Queued control hit the wrong server | a run reached a server started for another configuration | unique ports and run IDs per job; serialize GPU jobs with a lock |
| Conversion started during a 1M run | watchdog stopped the engine at 1.33 GiB available | never run two memory-heavy jobs at once; check what else is running at the timestamp of a guard stop |
| Compile during a benchmark (Windows) | watchdog stop at 0.58 GiB commit headroom | same |
| WSL2 resident mode over 9p | engine never became ready in 15 min | native Windows; arena mode in WSL; models on ext4 if WSL is required |
| Needle refusal | with thinking on, the model refused to repeat needles worded as secret passphrases | neutral needles (build codenames) |
| Agent replay with no tool calls | 297 tok/s "agent decode" with 0/10 valid calls (short predictable answers) | only compare replay medians when all tool calls are valid |
| 8-case tool test noise | identical weights differed by 1-3 cases between runs | 32-case suite for model comparisons |
| Empty answers | 0.1.74 serving layer dropped answers after a code fence in the reasoning | correctness gate with code fences + thinking on; use 0.1.77+ serving layer |
| Gate rule too strict | first run of a correctness gate failed on benign nondeterminism | compare streamed vs non-streamed twice; classify parser vs model failures |
| Windows paths split on ":" | a script treated `C:/...` as two paths | quote paths; test scripts on both OSes |
| Stale/partial download | a 20 GB shard stopped at its last chunks, "looked" complete | chunk progress file + full SHA256 before use |
| Driver/library mismatch after unattended upgrade | NVML errors, models fail to load | reload modules or reboot; hold driver packages; re-apply power limit |
| Prompt lookup left on | desktop GSQ 29K decode 202-213 instead of ~270 | record every engine default; A/B lookup per drafting depth |
| Docker cleanup removed evaluation images | SWE-bench agent images had to be rebuilt from the recipe | never prune images/volumes indiscriminately; keep build recipes |
| Path sanitization broke a published script | a regex unbalanced parentheses in an embedded Python heredoc | after any automated rewrite, run `bash -n` and compile embedded code |
| Hard links mistaken for duplicates | two experiment folders that looked like 57 GB freed 33 GB: one folder's 24 GB trunk was a hard link of a kept production file | list hard links (`fsutil hardlink list` / `stat -c %h`) before planning space; count disk by unique files |
| Q6_K_XL on a busy 64 GB Windows desktop | commit-limited: 34-44 tok/s, 3 crashes | compute commit, not only RAM; use direct Engram; dedicated-mode runs |
| Test tampering by the agent | an agent edited an existing test to match a wrong fix | held-out grader overwrites tests; tamper report per patch |
