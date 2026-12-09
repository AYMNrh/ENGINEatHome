# Shared profile files

| File | What | SHA256 |
|---|---|---|
| `expert-profile-uniform-40x256.bin` | uniform expert ranking (40 layers × 256 experts), as made by Strata's `tools/make_profile.py --n-layer 40 --n-expert 256` | `2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c` |
| `expert-profile-learned-coding-40x256.bin` | ranking learned from coding-agent traffic (`--expert-profile-save`); raised the desktop decode hit rate 87-91 % → 95-96 % | `9bc229225302d1862ceda8e26589317d601dd21727f510289f726cae5a4ff0b8` |
| `draft_vocab_latin143k.bin` | MTP draft-head token subset (143,013 Latin/code token ids) used by every validated profile; `convert_qwen4.py --model mtp-1207` copies it into the MTP pack | `6c55cd1a44ea1b48cffbcac8996d95d5046503508f8eb93f5fa86c4b42165963` |

These are small derived data files (token ids and expert rankings), not model weights. The expert profiles matter only
when not all experts fit on the GPU. For non-Latin languages extend the vocabulary with Strata's
`tools/draft_vocab.py --add cjk|cyrillic|arabic`; otherwise the drafter cannot propose those tokens.

## Profile templates

`profile.json` files are Strata serve configs with `${VAR}` placeholders:

| Placeholder | Source |
|---|---|
| `${STRATA_EXE}`, `${STRATA_TERMINAL}`, `${STRATA_LIB_DIR}`, `${STRATA_PYTHON}` | `$STRATA_RUNTIME/runtime.json` (written by `install_strata.py`) |
| `${MODELS_DIR}` | environment, or `--set MODELS_DIR=...` |
| `${KIT}`, `${LOG_DIR}` | the kit folder; `$LOG_DIR` or `<kit>/logs` |

Render one with `scripts/launch/render_profile.py`, or start it with `scripts/launch/serve.py`. Keys starting with `_`
are comments, and `python` selects the interpreter for the serving layer; neither is passed to the engine.
