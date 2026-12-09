# Licenses and attribution

This kit redistributes **no model weights, engine binaries, CUDA libraries or datasets**. It contains documentation,
measurements, scripts and three small derived data files (`profiles/common/`).

| Component | License | Notes |
|---|---|---|
| Kit documentation, profiles, measurements | as chosen by the kit's author | derived from the public ENGINEatHome research record |
| Kit scripts (`scripts/`, `skills/local-llm-optimization/scripts/`) | as chosen by the kit's author | written for and during the campaign; standard-library Python, PowerShell and bash |
| Qwen4-35B-A3B (base model) | Apache-2.0 | Qwen team; <https://huggingface.co/Qwen/Qwen4-35B-A3B> |
| Unsloth GGUF conversions (UD-* quantizations, Engram shards, MTP sidecar) | Apache-2.0 | <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF> |
| GSQ-RCO GGUFs | Apache-2.0 | ISTA-DASLab; <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF> |
| Strata engine, serving layer and conversion tools | MIT | <https://github.com/Niko1221/Strata>. Its release packages bundle NVIDIA CUDA runtime libraries under NVIDIA's own terms, and the Microsoft VC++ runtime on Windows; see each package's `licenses/` folder |
| Basalt (historical) | see its repository | <https://github.com/jesdga95/basalt> |
| llama.cpp (KLD tooling) | MIT | <https://github.com/ggml-org/llama.cpp> |
| SWE-bench Verified tasks | see the dataset card | only instance ids are referenced |
| WikiText-2 (KLD corpus) | CC BY-SA 3.0 | not redistributed; `make_corpus.py` rebuilds the corpus locally |

## Derived files in `profiles/common/`

- `draft_vocab_latin143k.bin`: token ids (int32) from the Qwen4 tokenizer (Apache-2.0), selected by Strata's
  `draft_vocab.py`.
- `expert-profile-*.bin`: expert rankings computed by Strata's tools from routing statistics of our own traffic.

## Scripts adapted from upstream tooling

`format_check.py`, `mix_gguf.py`, `build_native_dense.py`, `selective_server_pack.py` and `to_llama.py` read and write
GGUF files using the public GGUF specification. The last two need llama.cpp's `gguf-py` (MIT) and NumPy (BSD). Strata's
own tools (`qwen4_split_gguf.py`, `iq_pack.py`, `qwen4_mtp_rt.py`, `make_profile.py`, `draft_vocab.py`) are invoked from
your Strata installation and are not copied here.

When you redistribute a model you prepared with this kit (a converted trunk, a custom mix), keep the upstream license and
attribution of every source file. The provenance manifest written by `mix_gguf.py` records which tensors came from
which file.
