"""Configuration metadata for the Qwen4 campaign publication."""

SERVER = 'RTX 2080 Ti 22 GB, Ryzen 5 2600, 32 GB DDR4'
DESKTOP = 'RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB DDR5'
QWEN = 'unsloth/Qwen4-35B-A3B-GGUF'
QWEN_REVISION = '85a51187d937d87d799be9a10fa30732ee31432c'
QWEN_ARCH = 'Qwen4 MoE (qwen4exp), nominal 35B / 3B active, 40 trunk layers + MTP; GGUF storage includes a separate Engram table'
STRATA_LINUX = ('Strata 0.1.74 Linux CUDA 12.9 (v0.2.26)', '119f81f2e')
STRATA_WINDOWS = ('Strata 0.1.74 native Windows CUDA 13 (v0.2.26)', '4b13772d7b0a')
STRATA_WINDOWS_0177 = ('Strata 0.1.77 native Windows CUDA 13 (v0.2.29)', '84b1e8307f54')
STRATA_LINUX_0177 = ('Strata 0.1.77 Linux CUDA 12.9 (v0.2.29)', '3f72fa282604')
STRATA_OLD = ('Strata historical PR #7774', 'ac85058')
STRATA_WSL = ('Strata WSL2 PR #7774', 'ac85058')
LLAMA_NEW = ('llama.cpp b12977', '1579b0254')
LLAMA_INKLING = ('llama.cpp fork (binary reports e4a7ea6)', '7d3e5b1')
LLAMA_STOCK = ('llama.cpp b12843', '918fe46')
LLAMA_SWIFT = ('llama.cpp b12519', '98d67c8d536dc584897c4adb2510509796517222')
BASALT = ('Basalt native Windows', 'fe03cb21')

IQ4_NL = '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4'
Q8_NGRAM = '537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e'
QWEN_FILES = {
    'UD-IQ4_XS': ('513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c', IQ4_NL),
    'UD-IQ3_XXS': ('5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb', IQ4_NL),
    'UD-Q4_K_XL': ('c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8', IQ4_NL),
    'UD-Q4_K_M': ('e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76', IQ4_NL),
    'UD-Q6_K_XL': ('078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d', Q8_NGRAM),
    'UD-Q8_K_XL': ('fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7', Q8_NGRAM),
    'Q8_0': ('f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8', Q8_NGRAM),
}


def checkpoint(repo, revision, file, sha256):
    return dict(repository=repo, revision=revision, file=file, sha256=sha256)


def qwen_checkpoints(*quants):
    return [checkpoint(QWEN, QWEN_REVISION, f'{quant}/Qwen4-35B-A3B-{quant}-{i:05d}-of-00002.gguf', sha)
            for quant in quants for i, sha in enumerate(QWEN_FILES[quant], 1)]


INKLING = checkpoint('unsloth/Inkling-2-Mini-GGUF', '8078d149286eec7193795413b9e0643da6d11fa1', 'Inkling-2-Mini-UD-IQ3_XXS.gguf',
                     'fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657')
INK_OBL = checkpoint('OBLITERATUS/Inkling-2-Mini-OBLITERATED', 'c36a0ec6815b53feb95be185bdab6fac0241bcc0', 'Inkling-2-Mini-OBLITERATED-v2e-IQ4_NL.gguf',
                     '94bc6170c525c67a679c49b01c596b3474ed2ebb1f70c0d74cf7ae84')
INK_GSQ = checkpoint('ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF', 'f0da1097633dd7c2f5733e4077cff861be122245', 'Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf',
                     '8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb')
SWIFT = checkpoint('ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF', 'd74895bbe5db4bec1e0024e7cc87d59c02d7631a',
                   'Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf', '9aecf1cd41b2cb2f32a74e0d889e33855ebef43b26f43b43feb5720239e677e5')
GSQ_QWEN = checkpoint('ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF', '57c1c9fe', 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf',
                      '6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033')
GSQ_QWEN_S = checkpoint('ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF', '5ad37d06', 'Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf',
                        '4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6')
BASALT_PACK = checkpoint('jesdga/Qwen4-35B-A3B-Basalt', '03fa7457eda12655d96f8aa13cfe3b5852ff6f0c',
                         'Qwen4-35B-A3B-NVFP4.basalt', '40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9')


def model(name, status, hardware, quant, experts, dense, notes, *, files, quality=None, recipe='qwen4-reproduction.md', architecture=QWEN_ARCH):
    return dict(name=name, status=status, hardware=hardware, quantization=quant, experts=experts, dense=dense,
                notes=notes, architecture=architecture, checkpoints=files, quality=quality, recipe=recipe)


MODELS = {
    'server-iq4xs': model('Server Qwen4 UD-IQ4_XS', 'Qualified production weights', SERVER, 'Unsloth UD-IQ4_XS', 'IQ4_XS', 'Mixed Q8_0, Q5_K and Q6_K with canonical float tensors', 'Same trunk in the 256K and 1M profiles. The 10,240-slot budget includes experts with a pinned RAM complement for the resident path.', files=qwen_checkpoints('UD-IQ4_XS'), quality='iq4xs-eiq4nl'),
    'server-256k': model('Server Qwen4 256K INT8 KV', 'Server production (gateway default)', SERVER, 'Unsloth UD-IQ4_XS', 'IQ4_XS', 'Stock mixed quantization', 'The live 256K profile uses Strata 0.1.77 (engine and serving layer, since 2026-12-09; qualified with the production arguments: correctness gate passed, decode 125.6 / 137.2 tok/s at 4.3K / 29.4K), the official 2026-12-07 MTP at depth 3, the IQ4_NL Engram locked in RAM and 175 W. 0.1.77 fixes the 0.1.74 empty-answer parser bug. A two-pass drafting A/B on this exact configuration (2026-12-09) kept MTP depth 3 with prompt lookup: it was 7 % faster than depth 2 on the agent replay (172 vs 160 tok/s), while depth 2 without lookup was 8-10 % faster on fresh 106K-213K prompts (112 / 109 vs 102 / 101 tok/s); prompt lookup only helps depth 3 at long context. The 6/6 coding result is from the earlier ac85058 engine. Installation of the runtime and power-cap service are host operations.', files=qwen_checkpoints('UD-IQ4_XS'), quality='iq4xs-eiq4nl'),
    'server-selective-bf16': model('Server IQ4_XS + selective BF16', 'Experimental', SERVER, 'Custom IQ4_XS plus selective BF16', 'IQ4_XS, original trunk', 'BF16 QSA, shared expert and hyper-connection up projections; quantized GDN retained', 'B3 uses pinned RAM for the 2.19 GiB expert complement. This is the mixed option that reached approximately 100 tok/s at 105.8K. It remains a benchmark profile.', files=qwen_checkpoints('UD-IQ4_XS', 'UD-Q8_K_XL'), quality='iq4xs-selective-bf16-eiq4nl', recipe='mixed-precision.md'),
    'server-full-bf16': model('Server IQ4_XS + full BF16 dense', 'Experimental', SERVER, 'Custom IQ4_XS plus BF16', 'IQ4_XS, original trunk', '300 replacements in the source GGUF, covering selected attention, GDN, shared and HC tensors', 'B4 fits with 4.36 GiB of pinned expert complement. Early native-dense launch attempts failed. The corrected configuration creates Q8_0 verification copies and uses the FP16 tensor-core prefill path on SM75.', files=qwen_checkpoints('UD-IQ4_XS', 'UD-Q8_K_XL'), quality='iq4xs-bf16d-eiq4nl', recipe='mixed-precision.md'),
    'server-1m': model('Server Qwen4 1M Q4 KV', 'Experimental validated long-context profile', SERVER, 'Unsloth UD-IQ4_XS', 'IQ4_XS', 'Stock mixed quantization', 'Since 2026-12-09 the gateway profile runs Strata 0.1.77 with its arguments unchanged (MTP depth 2, Q4_0 KV, 1,048,576 tokens; 0.1.77 adds prompt lookup). Against a same-config ac85058 control it decoded 113.6 / 105.4 / 94.2 / 88.6 tok/s vs 100.5 / 100.2 / 89.6 / 84.2 at 4.3K-213K, passed the correctness and tool gate, and reached 979,629 tokens (prefill 934 tok/s, TTFT 17.5 min, decode 76.4 tok/s, needles found, engine RSS 26.8 GiB). One long-context capture: the profile stays experimental; ac85058 is kept for rollback. The 983,021-token captures below are the 2026-12-04 ac85058 runs at MTP depth 1. Ledger: bench/qwen4/server/gsq2/LEDGER.md.', files=qwen_checkpoints('UD-IQ4_XS')),
    'inkling-balanced': model('Inkling 2 Mini Balanced', 'Available alternative', SERVER, 'Unsloth UD-IQ3_XXS', 'IQ3_XXS mixture', 'Stock GGUF', 'Shares the original weight file and runtime with Maximum. The original qualification used Q8_0 KV and 204,800 configured tokens.', files=[INKLING], architecture='Inkling 2 Mini (inkling2_loop); see upstream architecture and parameter counts', recipe='inkling-turing-20261122.md'),
    'inkling-maximum': model('Inkling 2 Mini Maximum', 'Available alternative', SERVER, 'Unsloth UD-IQ3_XXS', 'IQ3_XXS mixture', 'Stock GGUF', 'The 262,144-token profile has 242,134 populated tokens in the historical qualification. The agent sweep had one passing patch that timed out.', files=[INKLING], architecture='Inkling 2 Mini (inkling2_loop); see upstream architecture and parameter counts', recipe='inkling-turing-20261122.md'),
    'inkling-gsq': model('Inkling 2 Mini GSQ 256K', 'Historical benchmark; checkpoint removed, profile retired 2026-12-09', SERVER, 'GSQ-RCO IQ3_S', 'GSQ-RCO checkpoint blend', 'Stock GSQ GGUF', 'The 256K capture uses microbatch 1,024 and no speculation. The cold/cached depth sweep is a separate workload. The checkpoint is no longer on the server, so the gateway profile was removed on 2026-12-09 and the profile generator refuses to rebuild it; the measurements remain as a historical record.', files=[INK_GSQ], architecture='Inkling 2 Mini (inkling2_loop); see upstream architecture and parameter counts'),
    'inkling-obliterated': model('Inkling 2 Mini OBLITERATED', 'Available experimental profile', SERVER, 'v2e IQ4_NL', 'IQ4_NL checkpoint blend', 'Stock v2e GGUF', 'The gateway supplies the chat template from stock Inkling. Its template used reasoning effort none for this replay; speed and tool behavior can differ from fully disabled thinking.', files=[INK_OBL], architecture='Inkling 2 Mini (inkling2_loop); see upstream architecture and parameter counts'),
    'qwen38-obliterated': model('Qwen3.8 27B OBLITERATED', 'Historical benchmark and optional profile', SERVER, 'Q4_K_M', 'Dense model', 'Q4_K_M mixture', 'Separate checkpoint from Inkling OBLITERATED. See the 65K benchmark and assistant-template qualification.', files=[checkpoint('OBLITERATUS/Qwen3.8-27B-OBLITERATED', 'a58c3b53b3ce71551eafde2ed5ec8df48e0f4ff8', 'Qwen3.8-27B-OBLITERATED-Q4_K_M.gguf', '1f74330b211a8253c96f1bf586cba6eb56d37117c97ed9e6eec18c198a4e7fe5')], architecture='Qwen3.8, 27B', recipe='obliterated-profile-and-ram-cache.md'),
    'swift': model('Swift 1.5 Qwen3.8 27B', 'Retired historical baseline', SERVER, 'GSQ-RCO IQ3_S MTP GGUF', 'Dense model', 'GSQ-RCO IQ3_S mixture', 'Removed on 2026-12-04. The checkpoint URL and hash are historical provenance.', files=[SWIFT], architecture='Qwen3.8, 27B', recipe='removed-models-20261115.md'),
    'bonsai2-pq2': model('Ternary Bonsai 2 27B PQ2_0', 'Historical benchmark; checkpoint removed', DESKTOP, 'PQ2_0 ternary GGUF', 'Dense model', 'PQ2_0 ternary mixture', 'Run 2026-11-16/17 with Prism llama.cpp b12128 and the DeepSeek Harness at 256K on the six frozen SWE-bench tasks, three attempts each: 8/18 strict, 12/18 graded patches, 244.9 task minutes (Strata Coder: 18/18 in 74.0). The local file is gone; the revision used at benchmark time was not recorded, so the listed revision is upstream main (last changed 2026-11-04, before the benchmark) with the same file name.', files=[checkpoint('prism-ml/Ternary-Bonsai-2-27B-gguf', '839bd57023c1558945afea70a74fa83c054f35f9', 'Ternary-Bonsai-2-27B-PQ2_0.gguf', '3907dc1658db1f78a9826bf8d5bcb8dc65db0d466388937af57f2294fae62ec1')], architecture='Ternary Bonsai 2, 27B dense', recipe='bonsai-dsh-256k-20261117.md'),
    'bonsai2-heretic-ptq1': model('Ternary Bonsai 2 27B Uncensored Heretic PTQ1_0', 'Not benchmarked; checkpoint removed 2026-12-09', DESKTOP, 'PTQ1_0 ternary GGUF', 'Dense model', 'PTQ1_0 ternary mixture', 'Downloaded 2026-10-07 (5,946,648,928 bytes, the same size and name as the upstream file) and kept on F: by request, but never used by a published benchmark or serving profile in this repository. Deleted on 2026-12-09 to free space; the checkpoint record below is for re-download.', files=[checkpoint('OS-Software/Ternary-Bonsai-2-27B-Uncensored-Heretic-GGUF', '5ab50fd49410941a8d4f97912303b1c7d458ffa2', 'Ternary-Bonsai-2-27B-Uncensored-Heretic-PTQ1_0.gguf', 'a18c3e17da397838305522b3ee877f9d2cbf4facd04ba01a394b22f3f3a477be')], architecture='Ternary Bonsai 2, 27B dense (uncensored fine-tune)', recipe='removed-models-20261115.md'),
    'dspine-drafter': model('Qwen3.8 27B DSpine b16 drafter', 'Historical benchmark; checkpoint removed 2026-12-09', DESKTOP, 'Q4_K_M community GGUF', 'Drafter (no routed experts)', 'Q4_K_M', 'Tencent DSpine block-16 drafter, run with the Huihui Qwen3.8-27B abliterated GSQ-RCO IQ3_S MTP target under WSL on a community llama.cpp port (2026-11-09): with the draft limited to three tokens it decoded 95.8 vs 79.8 tok/s for MTP3 on a near-filled 8K probe (+20.0 %, one probe per profile). Unused since the Qwen3.8 / Swift profiles were retired.', files=[checkpoint('aj9o9/Qwen3.8-27B-DSpine-b16-GGUF', '62e92414e114702e792ea7a4c37eba57b25bac8b', 'Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf', '0c6c984ac18611288d7b8f497bc347c4921e8231b1b6abf28650481eaf35ff55')], architecture='DSpine drafter for Qwen3.8 27B: five layers, block 16, 8,192-token draft window', recipe='dspine-results.md'),
    'ornith-dflash': model('Ornith 1.5 9B DFlash drafter', 'Historical benchmark; checkpoint removed 2026-12-09', DESKTOP, 'Q4_K_M community GGUF', 'Drafter (no routed experts)', 'Q4_K_M', 'DFlash drafter for Ornith 1.5 9B Uncensored Q5_K_M on llama.cpp b12110 (2026-11-13): at 64K fresh input, depth 8 averaged 136.5 decode tok/s across two synthetic coding prompts versus 89.9 with drafting off (one run per cell). The target GGUF publisher was unverified; speed only, coding quality not scored.', files=[checkpoint('abenzerps/Ornith-1.5-9B-DFlash-GGUF', '4ba29c7a17fb17ba07deb79e25ebdeb00fd01e01', 'Ornith-1.5-9B-DFlash-Q4_K_M.gguf', 'a6730c2bc06cd855946decd88ac392c413f74cdfe25903ec5dd6b922c2c173e1')], architecture='DFlash block drafter for Ornith 1.5 9B', recipe='ornith-9b-testing-20261113.md'),
    'eagle3-qwen35-9b': model('EAGLE-3 Qwen3.5 9B head', 'Historical benchmark; checkpoint removed 2026-12-09', DESKTOP, 'Q8_0 community GGUF', 'Drafter (no routed experts)', 'Q8_0', 'Cross-model drafter tried with the Ornith 1.5 9B target (2026-11-13): 51.8 decode tok/s at 64K with 4.95 % of proposals accepted on the code prompt, slower than drafting off (89.8); the edit run was skipped. The result applies to this target pairing only.', files=[checkpoint('dobriak/Eagle3-Qwen3.5-9B', 'ceaaaed6a006ba661a133b05225ab9439009cc8b', 'Eagle3-Qwen3.5-9B-Q8_0.gguf', '303f3ed518207abe8679fda382828141083800b02dc6e06688631d4a3d508a76')], architecture='EAGLE-3 draft head trained for Qwen3.5 9B', recipe='ornith-9b-testing-20261113.md'),
    'desktop-q4kxl': model('Desktop Qwen4 UD-Q4_K_XL', 'Previous desktop default (until 2026-12-09); rollback launcher', DESKTOP, 'Unsloth UD-Q4_K_XL', 'Q4_K / Q5_K with Q6_K exceptions', 'Stock Q8_0 and canonical float tensors', 'Kept as the rollback launcher win_serve-legacy-pr7774.sh (Strata ac85058, IQ4_NL Engram in RAM, 2026-12-07 MTP depth 2). The same trunk on Strata 0.1.77 is the q4kxl-0177 profile (Desktop Q4_K_XL + Q8_0 Engram). The native 0.1.74 E1b figures used a dedicated desktop. The 811K capture is a historical Q4 KV mmap run using ac85058.', files=qwen_checkpoints('UD-Q4_K_XL'), quality='q4kxl-eiq4nl'),
    'desktop-gsq-iq3xxs': model('Desktop Qwen4 GSQ-RCO IQ3_XXS + Q8_0 Engram', 'Desktop default coding profile since 2026-12-09 (gsq-fast); best measured coding productivity', DESKTOP, 'ISTA-DASLab GSQ-RCO IQ3_XXS', 'GSQ mixed IQ1_M to IQ3_S, RCO-searched per layer', 'Published GSQ allocation, kept exactly (format check: 911/911 types)', 'Numerical fidelity and measured coding capability diverged: this checkpoint has about 2.9x the KLD of Q4_K_XL with the same Q8_0 Engram (0.118 vs 0.041; 87.0% vs 92.5% top-1), yet in the controlled six-task SWE-bench comparison it passed 6/6 strict, like Q4_K_XL, in 28.1 minutes instead of 42.6, with fewer generated tokens and about 5 GiB less engine RAM. Six tasks and one run per configuration do not establish general superiority, and KLD remains the better measure of output fidelity. Profile `gsq-fast` (bench/qwen4/desktop/maxq/serve_profile.sh): Strata 0.1.77, shard 1 of the GSQ file, the official 2026-12-07 MTP iq4_nl pack at depth 2, the Unsloth Q8_0 Engram read directly from the SSD (same tensor and PLE metadata as the GSQ shard 2), INT8 KV, 262,144 tokens and prompt lookup disabled. Ledger: bench/qwen4/gsq/LEDGER.md.', files=[GSQ_QWEN, checkpoint(QWEN, QWEN_REVISION, 'UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf', Q8_NGRAM)], quality='gsq-iq3xxs-e8'),
    'server-gsq-iq3xxs': model('Server GSQ-RCO IQ3_XXS + IQ4_NL Engram', 'Measured 2026-12-09; not adopted', SERVER, 'ISTA-DASLab GSQ-RCO IQ3_XXS', 'GSQ mixed IQ1_M to IQ3_S, RCO-searched per layer', 'Published GSQ allocation, kept exactly', 'On the 2080 Ti all 10,240 experts fit in 15.9 GB of VRAM (IQ4_XS: 21.3 GB). With identical settings it decoded 4-11 % slower than stock IQ4_XS at 4.3K-213K. It completed the six-task SWE-bench subset 6/6 (IQ4_XS 5/6, one hallucinated tool call) but took 52.5 instead of 35.7 minutes and more energy per strict pass. Keeping the whole 256K INT8 KV in VRAM (18.6 GB) cut PCIe traffic and about 3 GB of RAM without improving decode. One run per configuration. Ledger: bench/qwen4/server/gsq2/LEDGER.md.', files=[GSQ_QWEN, checkpoint(QWEN, QWEN_REVISION, 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf', IQ4_NL)], quality='gsq-iq3xxs-eiq4nl'),
    'server-gsq-iq3s': model('Server GSQ-RCO IQ3_S + IQ4_NL Engram', 'Measured 2026-12-09; not adopted', SERVER, 'ISTA-DASLab GSQ-RCO IQ3_S', 'GSQ mixed IQ1_M to IQ3_S (mostly IQ3_S), RCO-searched per layer', 'Published GSQ allocation, kept exactly; dense pack identical to IQ3_XXS', 'Fits entirely in VRAM: all 10,240 experts in 16.9 GB, or 19.6 GB with the whole 256K INT8 KV. Runtime KLD 0.0929 (88.1 % top-1, 16 chunks) sits between IQ3_XXS (0.119) and IQ4_XS (0.057); the tool-call gate scored 32/32. With identical settings it decoded 7-12 % slower than IQ4_XS at every depth, so no SWE-bench run was made and no profile was kept. Ledger: bench/qwen4/server/gsq2/LEDGER.md.', files=[GSQ_QWEN_S, checkpoint(QWEN, QWEN_REVISION, 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf', IQ4_NL)]),
    'desktop-q4-q8': model('Desktop Q4_K_XL + Q8_0 Engram', 'Higher-fidelity general-purpose desktop alternative (q4kxl-0177)', DESKTOP, 'UD-Q4_K_XL trunk', 'Q4_K / Q5_K with Q6_K exceptions', 'Stock Q8_0 and canonical float tensors', 'The SSD-backed Q8_0 Engram uses a local read-only file and improves KLD modestly over IQ4_NL on the same trunk. Profile `q4kxl-0177` runs it on Strata 0.1.77 with the 2026-12-07 MTP at depth 2 and prompt lookup disabled: the Q4_K_XL side of the controlled coding comparison (6/6 strict, 42.6 minutes).', files=qwen_checkpoints('UD-Q4_K_XL', 'UD-Q8_K_XL'), quality='q4kxl-e8'),
    'desktop-mixq6': model('Desktop custom Q6_K + BF16 + Q8_0 Engram', 'Highest measured numerical fidelity (max-intelligence)', DESKTOP, 'Custom GGUF from UD-Q6_K_XL and UD-Q8_K_XL', 'Q6_K (original routed experts)', 'BF16 selected projections; other Q6 base tensors unchanged', 'Best measured practical distribution fidelity. The 512 MiB VRAM reserve assumes a dedicated GPU. The Q8_0 Engram is read-only SSD backed.', files=qwen_checkpoints('UD-Q6_K_XL', 'UD-Q8_K_XL'), quality='mix-q6e-bf16d-e8', recipe='mixed-precision.md'),
    'desktop-mixq6-1m': model('Desktop custom Q6 + BF16 maximum context', 'Recommended long-context alternative', DESKTOP, 'Custom Q6_K experts plus BF16 dense', 'Q6_K', 'BF16 selected projections', 'Validated with 1,020,043 prompt tokens and strict retrieval. 366 s first-token latency at that depth. KV streaming and a dedicated desktop are part of the measured setup.', files=qwen_checkpoints('UD-Q6_K_XL', 'UD-Q8_K_XL'), recipe='mixed-precision.md'),
    'desktop-mixq6-iq4': model('Desktop custom Q6 + BF16 + IQ4_NL Engram', 'Experimental; RAM variant blocked', DESKTOP, 'Custom Q6_K experts plus BF16 dense', 'Q6_K', 'BF16 selected projections', 'The SSD variant completed. The RAM variant hit the Windows watchdog twice, including 99.7 GiB committed and 1.85 GiB available. No timed RAM depth is valid.', files=qwen_checkpoints('UD-Q6_K_XL', 'UD-Q8_K_XL', 'UD-IQ4_XS'), quality='mixq6-bf16-eiq4nl', recipe='mixed-precision.md'),
    'desktop-q4-bf16': model('Desktop Q4_K_XL + BF16 dense', 'Historical benchmark; checkpoint removed 2026-12-09', DESKTOP, 'Custom Q4_K_XL plus BF16', 'Original Q4_K_XL mixture', 'Selected BF16 projections', 'The successful RAM run used resident experts, a 2,048-token prefill chunk and 512 MiB VRAM reserve. The direct run used a 4,096-token chunk and 1,024 MiB reserve. The earlier zero-copy launch failed; the surviving desktop benchmark uses a full converted trunk. Both converted variants (full and zero-copy) and the IQ4_XS + BF16 desktop pack were deleted on 2026-12-09 (unused by any profile); the recipe rebuilds them from the listed checkpoints.', files=qwen_checkpoints('UD-Q4_K_XL', 'UD-Q8_K_XL'), quality='q4bf16-eiq4nl', recipe='mixed-precision.md'),
    'desktop-q6kxl': model('Desktop Qwen4 UD-Q6_K_XL', 'Historical benchmark; converted trunk removed', DESKTOP, 'Unsloth UD-Q6_K_XL', 'Q6_K', 'Stock Q8_0 and canonical float tensors', 'Timed profile uses a read-only Q8_0 Engram. The earlier IQ4_NL/locked resident attempt fell back to SSD experts and failed some depths. The superseded local Strata conversion was removed.', files=qwen_checkpoints('UD-Q6_K_XL'), quality='q6kxl-e8'),
    'q80': model('Qwen4 Q8_0 quality control', 'Historical quality reference', DESKTOP, 'Q8_0', 'Q8_0', 'Q8_0 projections', 'Control that separates dense precision effects from Q8_0 routed experts. Original large intermediate weights were removed.', files=qwen_checkpoints('Q8_0'), quality='q80-e8', recipe='mixed-precision.md'),
    'q8kxl': model('Qwen4 UD-Q8_K_XL logit reference', 'Quality reference', DESKTOP, 'UD-Q8_K_XL', 'Q8_0', 'BF16 selected dense projections', 'Quantized reference for the 64-chunk KLD comparison. Logit dump PPL 5.932855. The bulky reference trunk was removed after scoring, and the 8.1 GB 64-chunk logit file was deleted on 2026-12-09 once the research campaign closed; weight hashes and recipe describe how to rebuild both.', files=qwen_checkpoints('UD-Q8_K_XL'), recipe='mixed-precision.md'),
    'basalt-mtp': model('Desktop Basalt NVFP4 + MTP', 'Historical benchmark; checkpoint removed', DESKTOP, 'Official Basalt NVFP4 pack', 'NVFP4 routed experts', 'Q6_K dense and INT8 tensor-core copies', 'Fastest fixed-prompt decode in this benchmark; replay attempted valid tools on only 1/10 turns. Basalt KLD was measured on the shared pack, independent of the headline MTP replay.', files=[BASALT_PACK], quality='basalt-nvfp4'),
    'basalt-dflash2': model('Desktop Basalt NVFP4 + DFlash2', 'Historical benchmark; checkpoint removed', DESKTOP, 'Official Basalt NVFP4 pack', 'NVFP4 routed experts', 'Q6_K dense and INT8 tensor-core copies', 'The default DFlash2 drafter used the same weight pack and only 1/10 replay turns made a valid tool call.', files=[BASALT_PACK], quality='basalt-nvfp4'),
    'desktop-wsl': model('Desktop Strata on WSL2', 'Superseded by native Windows', DESKTOP, 'Unsloth UD-Q4_K_XL and UD-Q4_K_M', 'Mixed Q4_K/Q5_K', 'Stock quantized projections', 'Data cover multiple WSL runs. Pinning, expert placement and thinking settings vary by run. Native Windows materially improved startup and reduced process overhead.', files=qwen_checkpoints('UD-Q4_K_XL', 'UD-Q4_K_M')),
    'desktop-llama': model('Desktop llama.cpp CUDA baseline', 'Historical benchmark', DESKTOP, 'Unsloth UD-Q4_K_XL', 'Q4_K/Q5_K with CPU placement on layers 16–39', 'Stock Q8_0', 'llama-bench fixed token workloads. Depth is the pre-populated llama-bench KV, while prefill processes a further 4,096 tokens. Figures are separate from API prompt measurements.', files=qwen_checkpoints('UD-Q4_K_XL')),
    'server-llama': model('Server llama.cpp Qwen4 baseline', 'Historical benchmark', SERVER, 'Unsloth UD-IQ3_XXS', 'IQ3_XXS', 'Stock quantized', 'llama-bench, f16 KV and Engram in RAM. The 0-depth and 32K-depth decode figures are a separate workload.', files=qwen_checkpoints('UD-IQ3_XXS')),
}


def run(model_id, engine, ctx, kv, mtp, engram, *, start=None, slots=None, commit=None, notes=None, bench='q4bench', **extra):
    return dict(model_id=model_id, engine=engine[0], commit=engine[1], context_capacity=ctx,
                kv=kv, mtp=mtp, engram=engram, startup_s=start, gpu_expert_slots=slots,
                windows_commit_gib=commit, notes=notes, workload=bench, **extra)


I4RAM = 'IQ4_NL locked RAM'
I4SSD = 'IQ4_NL read-only SSD'
Q8SSD = 'Q8_0 read-only SSD'
INT8 = 'int8'
Q4 = 'q4_0'
S2 = 262144
M1 = 1048576
RUNS = {
    'B0-prod-control': run('server-256k', STRATA_LINUX, S2, INT8, 2, I4RAM, start=96, slots=10240, expert_ram_gib=1.59, power_limit_w=175),
    'B3-iq4xs-selective-bf16': run('server-selective-bf16', STRATA_LINUX, S2, INT8, 2, I4RAM, start=102, slots=9858, expert_ram_gib=2.19, expert_hit_pct_29k=99.8, power_limit_w=175, request_ssd_read_mib=0.26, request_ssd_write_mib=15.97, request_swap_in_mib=0, request_swap_out_mib=0),
    'B4-iq4xs-all-bf16': run('server-full-bf16', STRATA_LINUX, S2, INT8, 2, I4RAM, start=111, slots=8491, expert_ram_gib=4.36, expert_hit_pct_29k=99, power_limit_w=175, request_ssd_read_mib=21.51, request_ssd_write_mib=18.25, request_swap_in_mib=2.67, request_swap_out_mib=0.71),
    'V0-A-ac85058-prod': run('server-256k', STRATA_OLD, S2, INT8, 2, I4RAM, notes='Engine A/B control'),
    'V1-B-0174-prod': run('server-256k', STRATA_LINUX, S2, INT8, 2, I4RAM, notes='Engine A/B, first 0.1.74 run'),
    'V2-C-0174-kvfp8': run('server-256k', STRATA_LINUX, S2, 'fp8', 2, I4RAM, notes='Experimental FP8 KV; software path on Turing'),
    'V3-B2-0174-prod-rep': run('server-256k', STRATA_LINUX, S2, INT8, 2, I4RAM, notes='Engine A/B, repeat'),
    'S0-iq4xs-ple4nl-ram-mtp2': run('server-iq4xs', STRATA_OLD, S2, None, 1, 'IQ4_NL RAM', notes='Early arena placement'),
    'S1-iq4xs-ple4nl-lock-resexp-mtp2': run('server-iq4xs', STRATA_OLD, S2, None, 1, I4RAM),
    'S2-iq4xs-ple4nl-lock-resexp-mtp2-deep': run('server-iq4xs', STRATA_OLD, 270336, INT8, 1, I4RAM),
    'S3-iq4xs-ple51-lock-resexp-mtp2': run('server-iq4xs', STRATA_OLD, S2, None, 1, 'Q5_1 locked RAM'),
    'S5b-iq4xs-ple4nl-1M-kvres': run('server-1m', STRATA_OLD, M1, INT8, 1, I4RAM, notes='INT8 KV memory stress; insufficient sustained headroom'),
    'S6-iq4xs-ple4nl-kvres-256k-cold': run('server-iq4xs', STRATA_OLD, 270336, INT8, 1, I4RAM, notes='First run; cold file/cache conditions'),
    'S6-iq4xs-ple4nl-kvres-256k-repeat': run('server-iq4xs', STRATA_OLD, 270336, INT8, 1, I4RAM, notes='Repeat after resident placement warmed'),
    'S7-iq4xs-ple4nl-1M-kvq4': run('server-1m', STRATA_OLD, M1, Q4, 1, I4RAM, notes='Qualified experimental capture, 24.3 GiB peak RAM'),
    'S8-mtp2': run('server-iq4xs', STRATA_OLD, 270336, INT8, 1, I4RAM),
    'S8-mtp4': run('server-iq4xs', STRATA_OLD, 270336, INT8, 3, I4RAM),
    **{f'S8b-depth{depth}': run('server-iq4xs', STRATA_OLD, S2, INT8, depth, I4RAM) for depth in (0, 1, 2, 4)},
    'S9-q4kxl-ple4nl-kvres-256k': run('desktop-q4kxl', STRATA_OLD, 270336, INT8, 1, I4RAM, hardware=SERVER, notes='Historical server Q4_K_XL trunk removed'),
    'S10-adaptive-spec5-minp04-lc2': run('server-iq4xs', STRATA_OLD, S2, INT8, 'adaptive', I4RAM),
    'S10-fixed-spec3': run('server-iq4xs', STRATA_OLD, S2, INT8, 2, I4RAM),
    'base-swift': run('swift', LLAMA_SWIFT, S2, Q4, 3, 'None'),
    'base-inkling-obliterated': run('inkling-obliterated', LLAMA_STOCK, S2, Q4, 0, 'None', notes='Only the replacement capture after correcting the bound process is valid'),
    'N1-native-q4kxl-prod': run('desktop-q4kxl', STRATA_OLD, S2, INT8, 2, I4RAM, start=91, slots=3878),
    'L1b-native-q4kxl-1m-q4kv-plemmap': run('desktop-q4kxl', STRATA_OLD, M1, Q4, 2, 'IQ4_NL OS file cache', notes='Normal desktop; stable up to 811,392 tokens'),
    'L1c-native-q4kxl-1m-actual': run('desktop-q4kxl', STRATA_OLD, M1, Q4, 2, 'IQ4_NL OS file cache', notes='Memory guard stopped the larger attempt'),
    'Q6r-native-q6kxl-resident': run('desktop-q6kxl', STRATA_OLD, S2, INT8, 2, I4RAM, notes='Partial/failed suite; expert SSD fallback'),
    'Q6r2-native-q6kxl-resident': run('desktop-q6kxl', STRATA_OLD, S2, INT8, 2, I4RAM, notes='Partial/failed suite; expert SSD fallback'),
    'E1a-ac85058-prod': run('desktop-q4kxl', STRATA_OLD, S2, INT8, 2, I4RAM, start=74, commit=94.7, notes='Dedicated desktop; replay produced zero valid tool calls'),
    'E1b-0174-prod': run('desktop-q4kxl', STRATA_WINDOWS, S2, INT8, 2, I4RAM, start=54, slots=4224, commit=94.8),
    'E3a-0174-q4kxl-e8direct': run('desktop-q4-q8', STRATA_WINDOWS, S2, INT8, 2, Q8SSD, start=54, slots=4246, commit=85.8),
    'E3b-0174-q6kxl-e8direct': run('desktop-q6kxl', STRATA_WINDOWS, S2, INT8, 2, Q8SSD, start=35, slots=3367, commit=90.6),
    'E3c-0174-q4kxl-eiq4nl-direct': run('desktop-q4kxl', STRATA_WINDOWS, S2, INT8, 2, I4SSD),
    'E3d-0174-q4kxl-e8mmap': run('desktop-q4-q8', STRATA_WINDOWS, S2, INT8, 2, 'Q8_0 OS file cache'),
    'E5a-0174-q6kxl-e8-q4kv-1m': run('desktop-q6kxl', STRATA_WINDOWS, M1, Q4, 2, Q8SSD, notes='The largest attempt overlapped a conversion and hit the RAM guard'),
    'E5b-0174-mixq6-e8-q4kv-1m': run('desktop-mixq6-1m', STRATA_WINDOWS, M1, Q4, 2, Q8SSD, commit=92.3, notes='1 GiB conversation cache; 8.9 GiB minimum available RAM'),
    'E5c-0174-mixq6-e8-q4kv-true1m': run('desktop-mixq6-1m', STRATA_WINDOWS, M1, Q4, 2, Q8SSD, commit=92.2, notes='1 GiB conversation cache; 8.5 GiB minimum available RAM; 80% of KV reads in VRAM'),
    'E6a-0174-mixq6bf16d-e8': run('desktop-mixq6', STRATA_WINDOWS, S2, INT8, 2, Q8SSD, start=25, slots=2257, commit=89.0, notes='1,024 MiB VRAM reserve'),
    'E6b-0174-mixq6-reserve512': run('desktop-mixq6', STRATA_WINDOWS, S2, INT8, 2, Q8SSD, slots=2509, commit=92.9, notes='512 MiB VRAM reserve'),
    'E9d-q4bf16-eiq4nl-direct': run('desktop-q4-bf16', STRATA_WINDOWS, S2, INT8, 2, I4SSD, start=37, slots=2795, commit=89.7, expert_hit_pct_29k=87.7, run_ssd_read_gib=26.98, run_ssd_write_gib=.19, request_page_out_mib=0),
    'E9f-q4bf16-eiq4nl-resident': run('desktop-q4-bf16', STRATA_WINDOWS, S2, INT8, 2, I4RAM, start=78, slots=3073, commit=97.4, expert_ram_gib=14.98, expert_hit_pct_29k=88.2, run_ssd_read_gib=40.18, run_ssd_write_gib=.15, request_page_out_mib=0),
    'E9e-mixq6-eiq4nl-direct': run('desktop-mixq6-iq4', STRATA_WINDOWS, S2, INT8, 2, I4SSD, start=41, slots=2392, commit=95, expert_hit_pct_29k=88.5, run_ssd_read_gib=31.31, run_ssd_write_gib=.35, request_page_out_mib=0),
    'E9g-mixq6-eiq4nl-resident': run('desktop-mixq6-iq4', STRATA_WINDOWS, S2, INT8, 2, I4RAM, start=50, slots=2356, commit=99.7, notes='Watchdog intervened twice; restarts changed residency; zero valid depth captures', run_ssd_read_gib=70.83, run_ssd_write_gib=.32),
    'E7a-basalt-nvfp4-df2': run('basalt-dflash2', BASALT, S2, INT8, 'DFlash2 (default)', 'Q8_0 read-only SSD', start=59, commit=91.8),
    'E7b-basalt-nvfp4-mtp': run('basalt-mtp', BASALT, S2, INT8, 'MTP (engine default depth)', 'Q8_0 read-only SSD', start=27, commit=92.0),
    'llamabench-desktop': run('desktop-llama', LLAMA_NEW, None, 'f16', 0, 'IQ4_NL RAM/CPU', bench='llama-bench pp4096/tg128'),
    'llamabench-server': run('server-llama', LLAMA_NEW, None, 'f16', 0, 'IQ4_NL RAM/CPU', bench='llama-bench tg128'),
    'llamabench-q8-reference': run('q8kxl', LLAMA_NEW, None, None, 0, 'Q8_0 RAM/CPU', bench='llama-bench pp4096/tg128'),
    'inkling-balanced-qualification': run('inkling-balanced', LLAMA_INKLING, 204800, 'q8_0', 0, 'None', bench='Inkling private offline coding + retrieval'),
    'inkling-maximum-qualification': run('inkling-maximum', LLAMA_INKLING, S2, 'q8_0', 0, 'None', bench='Inkling private offline coding + retrieval'),
    'gsq-256k-ub1024': run('inkling-gsq', LLAMA_STOCK, S2, 'q8_0', 0, 'None', bench='Inkling cold/cached depth sweep'),
    # Final production configurations (2026-12-08 / 2026-12-09, Strata 0.1.77)
    'SWE-gsq3xxs-sd0': run('desktop-gsq-iq3xxs', STRATA_WINDOWS_0177, S2, INT8, 2, Q8SSD, notes='gsq-fast production profile: 2026-12-07 MTP, prompt lookup off; the 6/6 SWE-bench configuration'),
    'SWE-q4kxl-sd0': run('desktop-q4-q8', STRATA_WINDOWS_0177, S2, INT8, 2, Q8SSD, notes='q4kxl-0177 profile: same settings as gsq-fast (controlled comparison)'),
    'A-d3on-p1': run('server-256k', STRATA_LINUX_0177, S2, INT8, 3, I4RAM, power_limit_w=175, bench='q4bench + tools + 6-turn agent replay', notes='Drafting A/B pass 1: MTP depth 3, prompt lookup on (production configuration)'),
    'A-d3off-p1': run('server-256k', STRATA_LINUX_0177, S2, INT8, 3, I4RAM, power_limit_w=175, bench='q4bench + tools + 6-turn agent replay', notes='Drafting A/B pass 1: MTP depth 3, prompt lookup off'),
    'A-d2on-p1': run('server-256k', STRATA_LINUX_0177, S2, INT8, 2, I4RAM, power_limit_w=175, bench='q4bench + tools + 6-turn agent replay', notes='Drafting A/B pass 1: MTP depth 2, prompt lookup on'),
    'A-d2off-p1': run('server-256k', STRATA_LINUX_0177, S2, INT8, 2, I4RAM, power_limit_w=175, bench='q4bench + tools + 6-turn agent replay', notes='Drafting A/B pass 1: MTP depth 2, prompt lookup off'),
    'A-d3on-p2': run('server-256k', STRATA_LINUX_0177, S2, INT8, 3, I4RAM, power_limit_w=175, bench='q4bench + tools + 6-turn agent replay', notes='Drafting A/B pass 2: MTP depth 3, prompt lookup on (production configuration)'),
    'A-d3off-p2': run('server-256k', STRATA_LINUX_0177, S2, INT8, 3, I4RAM, power_limit_w=175, bench='q4bench + tools + 6-turn agent replay', notes='Drafting A/B pass 2: MTP depth 3, prompt lookup off'),
    'A-d2on-p2': run('server-256k', STRATA_LINUX_0177, S2, INT8, 2, I4RAM, power_limit_w=175, bench='q4bench + tools + 6-turn agent replay', notes='Drafting A/B pass 2: MTP depth 2, prompt lookup on'),
    'A-d2off-p2': run('server-256k', STRATA_LINUX_0177, S2, INT8, 2, I4RAM, power_limit_w=175, bench='q4bench + tools + 6-turn agent replay', notes='Drafting A/B pass 2: MTP depth 2, prompt lookup off'),
    'M1-0177': run('server-1m', STRATA_LINUX_0177, M1, Q4, 2, I4RAM, power_limit_w=175, notes='qwen4-1m gateway configuration on 0.1.77 (since 2026-12-09)'),
    'M1-ac85058': run('server-1m', STRATA_OLD, M1, Q4, 2, I4RAM, power_limit_w=175, notes='Same-config control on the previous ac85058 engine'),
    'P2-iq4-id': run('server-256k', STRATA_LINUX_0177, S2, INT8, 2, I4RAM, power_limit_w=175, notes='2026-12-09 identical-settings comparison: MTP depth 2, prompt lookup off, STRATA_BF16_TC=1'),
    'P2-sel-id': run('server-selective-bf16', STRATA_LINUX_0177, S2, INT8, 2, I4RAM, power_limit_w=175, notes='2026-12-09 identical-settings comparison: MTP depth 2, prompt lookup off, STRATA_BF16_TC=1'),
    'P2-xxs-id': run('server-gsq-iq3xxs', STRATA_LINUX_0177, S2, INT8, 2, I4RAM, power_limit_w=175, notes='2026-12-09 identical-settings comparison: MTP depth 2, prompt lookup off, STRATA_BF16_TC=1'),
    'P2-iq3s-id': run('server-gsq-iq3s', STRATA_LINUX_0177, S2, INT8, 2, I4RAM, power_limit_w=175, notes='2026-12-09 identical-settings comparison: MTP depth 2, prompt lookup off, STRATA_BF16_TC=1'),
}

# WSL runs share a runtime; the historic requested depth and measured placement remain separate by label.
for label, context, kv, engram in (
        ('D0-q4km-ple4nl-arena-mtp2', None, None, 'IQ4_NL'),
        ('D1-q4km-ple4nl-arena-lock-kvres-mtp2', None, None, I4RAM),
        ('D2-q4km-ple8-arena-lock-kvres-mtp2', None, None, 'Q8_0 locked RAM'),
        ('D3b-q4kxl-ple4nl-arena-kvres-mtp2', None, None, I4RAM),
        ('D4-q4kxl-ple4nl-arena-kvres-256k', S2, INT8, I4RAM),
        ('D4c-control-uniform', S2, INT8, I4RAM),
        ('D5-q4kxl-ple4nl-learnedprof', S2, INT8, I4RAM),
        ('D6-q4kxl-learned-thinkhigh', S2, INT8, I4RAM)):
    RUNS[label] = run('desktop-wsl', STRATA_WSL, context, kv, 2 if label.startswith(('D4', 'D5', 'D6')) else None,
                      engram, start=330 if label.startswith('D5-') else None,
                      notes='Thinking high; 1,024-token generation cap' if label.startswith('D6-') else None)

CODING = {
    'qwen4-iq4xs-server': ('server-256k', STRATA_OLD, INT8, 2, I4RAM),
    'qwen4-q4kxl-desktop': ('desktop-q4kxl', STRATA_OLD, INT8, 2, I4RAM),
    'qwen4-q4kxl-0174-desktop': ('desktop-q4kxl', STRATA_WINDOWS, INT8, 2, I4RAM),
    'qwen4-mixq6bf16d-desktop': ('desktop-mixq6', STRATA_WINDOWS, INT8, 2, Q8SSD),
    'swift-server': ('swift', LLAMA_SWIFT, Q4, 3, 'None'),
    'inkling-max-server': ('inkling-maximum', LLAMA_INKLING, 'q8_0', 0, 'None'),
    'qwen4-gsq3xxs-desktop': ('desktop-gsq-iq3xxs', STRATA_WINDOWS_0177, INT8, 2, Q8SSD),
    'qwen4-q4kxl-0177-desktop': ('desktop-q4-q8', STRATA_WINDOWS_0177, INT8, 2, Q8SSD),
    'srv-iq4xs-id': ('server-256k', STRATA_LINUX_0177, INT8, 2, I4RAM),
    'srv-gsq3xxs-id': ('server-gsq-iq3xxs', STRATA_LINUX_0177, INT8, 2, I4RAM),
}
