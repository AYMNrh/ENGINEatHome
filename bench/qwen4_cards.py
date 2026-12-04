"""Render the Qwen4-35B-A3B / Strata cards from docs/results/qwen4-strata-20261204.json; no inference.

    python -m bench.qwen4_cards
"""
from bench.render_cards import Card, load, GREEN, CYAN, AMBER, MUTED, WHITE, BORDER

DATE = '04 DEC 2026'


def server_card(d):
    s = d['server']
    prod = next(r for r in s['mtp_depth'] if r['run'] == 'S10-fixed-spec3')
    deep = s['depth_1_long_context']
    c = Card('QWEN4-35B-A3B / SERVER PRODUCTION', 'UD-IQ4_XS / Strata ac85058 / all 10,240 experts in VRAM / RTX 2080 Ti 22GB / 175 W', '01', DATE)
    c.metric(0, 'GATEWAY DEFAULT', 'qwen4-256k', 'qualified; qwen4-1m for 1M', GREEN)
    c.metric(1, 'SWE-BENCH AGENT SET', '6/6', 'strict, 58 min, 0 tool errors', GREEN)
    c.metric(2, 'DECODE AT 4.3K', f'{prod["decode_4k"]:.0f} tok/s', f'{prod["decode_29k"]:.0f} at 29.4K / MTP depth 2', CYAN)
    c.metric(3, 'LONGEST ACTUAL INPUT', f'{deep[-1]["actual_tokens"]:,}', f'{deep[-1]["decode_tps"]:.1f} tok/s, needles found', CYAN)
    c.text(70, 375, 'PRODUCTION / MTP DEPTH 2 / tok/s', 23, WHITE, True, width=680)
    rows = [(f'Decode 4.3K', prod['decode_4k']), (f'Decode 29.4K', prod['decode_29k']), ('Agent replay median', prod['agent_median'])]
    for i, (label, v) in enumerate(rows):
        c.bar(70, 470 + i * 110, 640, v, 160, GREEN, f'{label}  {v:.1f}')
    c.text(800, 375, 'LONG CONTEXT / MTP DEPTH 1 / decode tok/s', 23, WHITE, True, width=700)
    for i, r in enumerate(deep[2:]):
        kv = 'int8' if r['kv'] == 'int8' else 'q4 KV'
        c.bar(800, 470 + i * 110, 640, r['decode_tps'], 160, CYAN,
              f'{r["actual_tokens"]:,} {kv}  {r["decode_tps"]:.1f}  TTFT {r["ttft_s"]:.0f} s')
    c.text(70, 885, 'Common scale 0 to 160 tok/s. Prefill 1,365-1,636 tok/s to 213K; 941 at 983K (q4 KV). VRAM 21.3 GB.', 21, GREEN, width=1480)
    c.footer(['--spec 3 = MTP depth 2 (production): best on agent turns. Long-context runs used --spec 2 (depth 1).',
              'Depth tests: thinking off, 256-token answers, 2 strict needles each. One run per point.',
              '1M uses the separate qwen4-1m profile (q4_0 KV, 24.3 of 30 GiB RAM peak, TTFT 17 min at 983K).'])
    c.save('qwen4-server-production.png')


def desktop_card(d):
    k = d['desktop']
    n = k['native_vs_wsl']
    lc = k['long_context_q4kv_mmap_engram']
    c = Card('QWEN4-35B-A3B / DESKTOP NATIVE WINDOWS', 'UD-Q4_K_XL / Strata ac85058 native (MSVC + CUDA 13.3) / RTX 5070 Ti 16GB / MTP depth 2', '02', DATE)
    c.metric(0, 'START TO READY', f'{n["ready_s"]["native"]} s', f'vs {n["ready_s"]["wsl"]} s in WSL2', GREEN)
    c.metric(1, 'DECODE AT 4.3K', f'{n["decode_tps"]["native"][0]:.0f} tok/s', f'{n["decode_tps"]["native"][2]:.0f} at 106K', GREEN)
    c.metric(2, 'PREFILL AT 106K', f'{n["prefill_tps"]["native"][2]:,} tok/s', f'vs {n["prefill_tps"]["wsl"][2]:,} in WSL2', CYAN)
    c.metric(3, 'LONGEST ACTUAL INPUT', f'{lc[-1]["actual_tokens"]:,}', f'{lc[-1]["decode_tps"]:.1f} tok/s, needles found', CYAN)
    c.text(70, 375, 'NATIVE VS WSL2 / decode tok/s', 23, WHITE, True, width=680)
    for i, t in enumerate(n['decode_tps']['tokens']):
        a, b = n['decode_tps']['native'][i], n['decode_tps']['wsl'][i]
        y = 462 + i * 140
        c.bar(70, y, 640, a, 200, GREEN, f'{t:,}  native {a:.1f}')
        c.bar(70, y + 62, 640, b, 200, MUTED, f'{t:,}  WSL2 {b:.1f}')
    c.text(800, 375, 'LONG CONTEXT / q4 KV + mmap engram / decode tok/s', 23, WHITE, True, width=700)
    for i, r in enumerate(lc):
        c.bar(800, 470 + i * 110, 640, r['decode_tps'], 200, CYAN,
              f'{r["actual_tokens"]:,}  {r["decode_tps"]:.1f}  TTFT {r["ttft_s"]:.0f} s')
    c.text(800, 800, 'Common scale 0 to 200 tok/s.', 21, MUTED, width=700)
    c.text(70, 885, 'VRAM 15.0 GB (under the ~15.5 GB WDDM cliff); expert cache 3,878 slots; host 36.5 GB.', 21, GREEN, width=1480)
    c.footer(['UD-Q4_K_XL is the practical maximum: Q6_K_XL does not fit beside the normal desktop load.',
              'A true ~1.0M prompt hit the RAM / Windows commit limit; ~811K is the practical ceiling.',
              'Desktop runs vary 15-20 % run to run (interactive machine); one run per point.'])
    c.save('qwen4-desktop-native.png')


def agentic_card(d):
    a = d['agentic_coding']
    ms = a['models']
    short = ['Qwen4 IQ4_XS server', 'Qwen4 Q4_K_XL desktop', 'Swift 1.5 (removed)', 'Inkling Maximum']
    colors = [GREEN, CYAN, MUTED, MUTED]
    c = Card('AGENTIC CODING / SWE-BENCH VERIFIED (6 TASKS)', 'DSH agent through the real endpoint / graded by the tasks\' own unit tests / one run per task', '03', DATE)
    for i, (m, name, col) in enumerate(zip(ms, short, colors)):
        c.metric(i, name.upper()[:24], f'{m["strict"]}/6', f'{m["minutes"]:.0f} min, {m["tool_errors"]} tool error' + ('' if m['tool_errors'] == 1 else 's'), GREEN if m['strict'] == 6 else AMBER)
    c.text(70, 375, 'TOTAL TIME FOR THE 6 TASKS / minutes (lower is better)', 23, WHITE, True, width=1400)
    for i, (m, name, col) in enumerate(zip(ms, short, colors)):
        c.bar(70, 455 + i * 85, 1380, m['minutes'], 120, col,
              f'{name}  {m["minutes"]:.0f} min  /  {m["strict"]}/6 strict, {m["passed"]}/6 tests  /  {m["tool_calls"]} tool calls')
    c.text(70, 800, 'Common scale 0 to 120 min.', 21, MUTED, width=700)
    c.text(70, 845, 'Desktop miss (sphinx-10449): wrong fix plus an edited test. Inkling miss (sphinx-10323): passing patch, timed out.', 20, AMBER, width=1480)
    c.text(70, 880, 'Swift and Inkling ran on the same server and gateway; the desktop ran Strata native on the 5070 Ti.', 20, MUTED, width=1480)
    c.footer(['Strict = unit tests pass AND the agent finished by itself within 40 minutes.',
              'One run per task: a one-task difference is not evidence that one quant is better.',
              'Same frozen task images, prompt and timeout for every model.'])
    c.save('qwen4-agentic-coding.png')


def baseline_card(d):
    b = d['server_baselines_same_harness']
    rows = b['rows']
    sw, ink, q4 = rows
    c = Card('SERVER: QWEN4 STRATA VS PREVIOUS PROFILES', 'Same harness, same RTX 2080 Ti at 175 W, thinking off / single stream', '04', DATE)
    c.metric(0, 'DECODE AT 4K', f'{q4["decode"]["4k"] / sw["decode"]["4k"]:.1f}x', f'{q4["decode"]["4k"]:.0f} vs Swift {sw["decode"]["4k"]:.0f} tok/s', GREEN)
    c.metric(1, 'DECODE AT 30K', f'{q4["decode"]["30k"] / sw["decode"]["30k"]:.1f}x', f'{q4["decode"]["30k"]:.0f} vs Swift {sw["decode"]["30k"]:.0f} tok/s', GREEN)
    c.metric(2, 'TTFT AT ~106K', f'{q4["ttft_106k_s"]} s', f'vs Swift {sw["ttft_106k_s"]} s', CYAN)
    c.metric(3, 'AGENT REPLAY', f'{q4["agent_median"]:.0f} tok/s', f'vs Swift {sw["agent_median"]:.0f}, Inkling {ink["agent_median"]:.0f}', CYAN)
    c.text(70, 375, 'DECODE AT 4K / tok/s', 23, WHITE, True, width=680)
    c.text(800, 375, 'DECODE AT ~30K / tok/s', 23, WHITE, True, width=680)
    for i, (name, r, col) in enumerate([('Qwen4 Strata', q4, GREEN), ('Inkling OBLITERATED', ink, CYAN), ('Swift 1.5', sw, MUTED)]):
        c.bar(70, 470 + i * 100, 640, r['decode']['4k'], 130, col, f'{name}  {r["decode"]["4k"]:.1f}')
        c.bar(800, 470 + i * 100, 640, r['decode']['30k'], 130, col, f'{name}  {r["decode"]["30k"]:.1f}')
    lc = b['llamacpp_qwen4']
    c.text(70, 800, f'llama.cpp Qwen4 (llama-bench, UD-IQ3_XXS, no MTP): {lc["d0"]} at d0, {lc["d32k"]} at d32K: other harness, not on the bars.', 19, MUTED, width=1480)
    c.text(70, 860, 'Common scale 0 to 130 tok/s. Strata reads only the 2,048 cells the indexer selects (true sparse QSA).', 21, GREEN, width=1480)
    c.footer(['Qwen4 row: production MTP depth 2 at 4K and 30K (S10); TTFT at 106K is prefill, independent of depth.',
              'Swift: Qwen3.8-27B GSQ IQ3_S, MTP3, q4 KV (removed 2026-12-04). Inkling: OBLITERATED IQ4_NL, q4 KV.',
              'Agent replays: Swift/Inkling 8 turns to ~21K, Qwen4 6 turns to ~19K. One run per point.'])
    c.save('qwen4-server-vs-previous.png')


def render():
    d = load('qwen4-strata-20261204.json')
    server_card(d)
    desktop_card(d)
    agentic_card(d)
    baseline_card(d)


if __name__ == '__main__':
    render()
