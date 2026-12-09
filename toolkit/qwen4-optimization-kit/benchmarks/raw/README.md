# Raw evidence

These are the unedited per-request rows behind every table in this kit. Paths and hosts were removed. One JSON object per
line; the schema is in [../METHODOLOGY.md](../METHODOLOGY.md).

| File | Machine | Contents (run labels) |
|---|---|---|
| `strata-desktop-0177.jsonl` | desktop | **production checks**: `SWE-gsq3xxs-sd0` (gsq-fast), `SWE-q4kxl-sd0` (q4kxl-0177), Strata 0.1.77 |
| `strata-desktop.jsonl` | desktop | 0.1.74 campaign: E1 engine A/B, E3 direct Engram, E5 1M context (`E5c...true1m` = 1,020,043 tokens), E6 custom Q6 + BF16 (`E6b` = 512 MiB reserve), E9 BF16-dense variants |
| `basalt-desktop.jsonl` | desktop | Basalt NVFP4 with DFlash2 (`E7a`) and MTP (`E7b`) |
| `quick-eval.jsonl` | desktop | 32-case tool / IF / code suite per configuration |
| `strata-server-mixed.jsonl` | server | `B0` production control (0.1.74), `B3` selective BF16, `B4` full BF16 |
| `strata-server-engine-ab.jsonl` | server | `V0` ac85058, `V1`/`V3` 0.1.74, `V2` fp8 KV |
| `server-20261209-q4bench.jsonl` | server | `P2-*-id` identical-settings comparison (IQ4_XS, selective BF16, GSQ IQ3_XXS, GSQ IQ3_S); `P3` whole-KV-in-VRAM; `O-*` optimized; `A-<depth><lookup>-p<pass>` drafting A/B; `M1-0177` / `M1-ac85058` 1M migration |
| `server-20261209-draft-ab.json` | server | drafting A/B summary + decision (from `draft_ab_report.py`) |
| `server-20261209-gsq-summary.json` | server | loads, memory, energy, correctness and KLD per run of the server comparison |
| `server-20261209-swe.json` | server | per-task coding metrics, server IQ4_XS vs GSQ (identical settings) |
| `coding.jsonl` | both | per-task coding rows for every evaluated configuration (historical and controlled) |
| `coding-controlled.json`, `coding-controlled-server.json` | desktop / server | controlled coding comparison summaries |
| `desktop-20261208-swe-*.jsonl` | desktop | per-task rows of the controlled desktop comparison |
| `quality.json` | desktop | llama.cpp KLD / top-1 / perplexity per weight set |

Regenerate a table from the rows yourself. For example, the drafting A/B:

```bash
mkdir ab && cp benchmarks/raw/server-20261209-q4bench.jsonl ab/q4bench.jsonl
python scripts/benchmarking/draft_ab_report.py ab        # prints the table and writes ab/draftab.json
```
