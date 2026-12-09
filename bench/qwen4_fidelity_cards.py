"""Render the README fidelity cards from the published Qwen4 measurements."""

from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

from bench.qwen4.publication import fidelity_ranking
from bench.render_cards import CYAN, GREEN, MUTED, ROOT, WHITE, Card, load
from bench.swift_serving_cards import draw_throughput


# Use the named captures from the leaderboard, keeping RAM and SSD runs separate.
PERFORMANCE_RUNS = {
    'desktop-mixq6': ('E6b-0174-mixq6-reserve512',),
    'desktop-mixq6-iq4': ('E9e-mixq6-eiq4nl-direct',),
    'desktop-q6kxl': ('E3b-0174-q6kxl-e8direct',),
    'desktop-q4-bf16': ('E9f-q4bf16-eiq4nl-resident', 'E9d-q4bf16-eiq4nl-direct'),
    'desktop-q4-q8': ('E3a-0174-q4kxl-e8direct',),
    'desktop-q4kxl': ('E1b-0174-prod',),
    'server-full-bf16': ('B4-iq4xs-all-bf16',),
    'server-selective-bf16': ('B3-iq4xs-selective-bf16',),
    'server-256k': ('B0-prod-control',),
    'basalt-mtp': ('E7b-basalt-nvfp4-mtp',),
    'q80': (),
    'server-gsq-iq3xxs': (),   # 2026-12-09 server study; q4bench captures in bench/qwen4/server/gsq2/results
    'desktop-gsq-iq3xxs': (),   # coding-run profile; its q4bench captures are in docs/results/gsq-rco-20261208.json
}


def performance_captures(model_id, records):
    captures = []
    for run in PERFORMANCE_RUNS[model_id]:
        rows = [r for r in records if r['run'] == run and r['kind'] == 'depth'
                and r['valid'] and r['model_id'] == model_id]
        if not rows:
            raise ValueError(f'No valid depth measurements for {run}')
        captures.append(sorted(rows, key=lambda r: r['metrics']['prompt_tokens']))
    return captures


def format_stat(value, decimals=0):
    return f'{value:,.{decimals}f}' if value is not None else 'N/A'


def draw_performance(card, captures):
    run = captures[0][0]
    chart_rows = []
    split_placement = len(captures) > 1
    for rows in captures:
        for row in rows:
            m = row['metrics']
            label = f'{m["prompt_tokens"]:,} tokens'
            if split_placement:
                label += f' / {row["engram"].split()[-1]}'
            vram = m['vram_peak_mib'] / 1024 if m.get('vram_peak_mib') is not None else None
            details = (
                f'{format_stat(m["ttft_s"], 2)} s TTFT / {format_stat(vram, 2)} GiB VRAM',
                f'{format_stat(m.get("sys_ram_used_peak_gib"), 2)} GiB RAM / '
                f'{format_stat(m.get("disk_read_mib"), 1)} MiB read / '
                f'{format_stat(m.get("power_mean_w"), 1)} W avg',
            )
            chart_rows.append((label, details, m['prefill_tok_s'], m['decode_tok_s']))
    draw_throughput(card, chart_rows, input_heading='ACTUAL PROMPT TOKENS',
                    prefill_max=10_000, decode_max=300, row_spacing=95 if split_placement else 126)

    draft = f'MTP depth {run["mtp"]}' if isinstance(run['mtp'], int) else run['mtp']
    engram = 'IQ4_NL RAM and SSD' if split_placement else run['engram']
    card.text(70, 846,
              f'{run["engine"]} / {run["context_capacity"]:,} capacity / {run["kv"].upper()} KV / {draft} / {engram} Engram',
              20, MUTED)
    card.text(70, 877, 'Bar scales: prefill 0–10,000 tok/s / decode 0–300 tok/s', 19, MUTED)


def draw_quality_control(card, metrics):
    card.text(70, 375, 'PERPLEXITY / CAMPAIGN CORPUS', 25, WHITE, True)
    for i, (label, value, color) in enumerate((
        ('Q8_0 quality control', metrics['perplexity'], CYAN),
        ('UD-Q8_K_XL reference', metrics['reference_ppl'], GREEN),
    )):
        y = 453 + i * 126
        card.text(70, y - 8, label, 29, WHITE, True)
        card.bar(560, y + 32, 890, value, 7, color, f'{value:.4f}')
    card.text(70, 755, 'No matched serving benchmark for this quality control.', 24, MUTED)
    card.text(70, 877, 'Bar scale: perplexity 0–7', 19, MUTED)


def render_card(model, record, captures, kld_rank, top_rank, count, filename):
    m = record['metrics']
    gpu = model['hardware'].split(',')[0]
    card = Card(model['name'].upper(), f'{gpu} / {model["status"]}', f'{kld_rank:02d}', '05 DEC 2026')
    card.metric(0, 'KLD RANK', f'#{kld_rank} / {count}', f'Top-1 rank #{top_rank} of {count}')
    card.metric(1, 'MEAN KLD', f'{m["kld"]:.5f}', 'Lower is closer', CYAN)
    card.metric(2, 'TOP-1 AGREEMENT', f'{m["top1_pct"]:.2f}%', 'Higher is closer')
    card.metric(3, 'PERPLEXITY', f'{m["perplexity"]:.4f}', f'Reference {m["reference_ppl"]:.4f}', CYAN)

    if captures:
        draw_performance(card, captures)
    else:
        draw_quality_control(card, m)
    card.footer([f'Fidelity reference: UD-Q8_K_XL + Q8_0 Engram. Scoring: {record["engine"]}, 16,320 tokens.',
                 f'Routed experts: {model["experts"]}',
                 f'Dense weights: {model["dense"]}'])
    card.save(filename)


def main():
    data = load('qwen4-campaign.json')
    ranked = fidelity_ranking(data['records'])
    entries = []
    for kld_rank, top_rank, record in ranked:
        slug = record['model_id']
        model = data['models'][slug]
        title = f'#{kld_rank} · {model["name"]}'
        filename = f'qwen4-benchmark-{slug}.png'
        captures = performance_captures(slug, data['records'])
        render_card(model, record, captures, kld_rank, top_rank, len(ranked), filename)
        m = record['metrics']
        scores = f'KLD {m["kld"]:.5f} · Top-1 {m["top1_pct"]:.2f}% (#{top_rank}) · PPL {m["perplexity"]:.4f}'
        decodes = [f'{r["metrics"]["decode_tok_s"]:.1f}' for rows in captures for r in rows
                   if 29_000 <= r['metrics']['prompt_tokens'] <= 32_768]
        speed = ' · No matched serving run'
        if decodes:
            outcomes = ' / '.join(decodes)
            placement = ' (RAM / SSD)' if len(decodes) == 2 else ''
            speed = f' · 29K decode {outcomes} tok/s{placement}'
        summary = f'{title} · {scores}{speed}'
        image = f'[![{summary}](docs/assets/{filename})](docs/models/{slug}.md)'
        if kld_rank == 1:
            image = f'**{summary}**\n\n{image}'
        else:
            image = f'<details>\n<summary>{escape(summary)}</summary>\n\n{image}\n\n</details>'
        entries.append(image)

    readme = ROOT / 'README.md'
    start = '<!-- QWEN4 FIDELITY CARDS START -->'
    end = '<!-- QWEN4 FIDELITY CARDS END -->'
    before, remainder = readme.read_text(encoding='utf-8').split(start, 1)
    _, after = remainder.split(end, 1)
    with NamedTemporaryFile(dir=readme.parent, mode='w', encoding='utf-8', newline='\n', delete=False) as output:
        temporary = Path(output.name)
        output.write(before + start + '\n\n' + '\n\n'.join(entries) + '\n\n' + end + after)
    try:
        temporary.replace(readme)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
