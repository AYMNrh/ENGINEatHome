"""Render the README fidelity cards from the published Qwen4 measurements."""

from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

from bench.qwen4.publication import fidelity_ranking
from bench.render_cards import BORDER, CYAN, MUTED, ROOT, WHITE, Card, load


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
    card.rect((52, 367, 1548, 870), outline=BORDER)
    card.text(77, 387, 'INFERENCE BENCHMARK', 26, WHITE, True)
    if not captures:
        card.text(77, 456, 'No matched serving benchmark for this quality control.', 24, MUTED)
        return

    run = captures[0][0]
    draft = f'MTP depth {run["mtp"]}' if isinstance(run['mtp'], int) else run['mtp']
    card.text(77, 427, f'{run["engine"]} · {run["context_capacity"]:,} capacity · {run["kv"].upper()} KV · {draft}',
              22, MUTED)
    columns = (77, 265, 453, 641, 813, 991, 1172, 1352)
    labels = ('PROMPT TOKENS', 'DECODE tok/s', 'PREFILL tok/s', 'TTFT s', 'VRAM GiB',
              'HOST RAM GiB', 'READ MiB', 'MEAN GPU W')
    for x, label in zip(columns, labels):
        card.text(x, 476, label, 20, MUTED, True, width=175)

    y = 520
    for rows in captures:
        run = rows[0]
        details = [run['run'], f'{run["engram"]} Engram']
        if run.get('startup_s') is not None:
            details.append(f'{run["startup_s"]} s startup')
        if run.get('windows_commit_gib') is not None:
            details.append(f'{run["windows_commit_gib"]} GiB Windows commit')
        card.text(77, y, ' · '.join(details), 20, MUTED)
        y += 37
        for row in rows:
            m = row['metrics']
            vram = m['vram_peak_mib'] / 1024 if m.get('vram_peak_mib') is not None else None
            values = (
                format_stat(m['prompt_tokens']), format_stat(m['decode_tok_s'], 1),
                format_stat(m['prefill_tok_s']), format_stat(m['ttft_s'], 2),
                format_stat(vram, 2), format_stat(m.get('sys_ram_used_peak_gib'), 2),
                format_stat(m.get('disk_read_mib'), 1), format_stat(m.get('power_mean_w'), 1),
            )
            for x, value in zip(columns, values):
                card.text(x, y, value, 26, CYAN if x == columns[1] else WHITE, width=175)
            y += 41
        y += 12


def render_card(model, record, captures, kld_rank, top_rank, count, filename):
    m = record['metrics']
    gpu = model['hardware'].split(',')[0]
    card = Card(model['name'].upper(), f'{gpu} / {model["status"]}', f'{kld_rank:02d}', '05 DEC 2026')
    card.metric(0, 'KLD RANK', f'#{kld_rank} / {count}', f'Top-1 rank #{top_rank} of {count}')
    card.metric(1, 'MEAN KLD', f'{m["kld"]:.5f}', 'Lower is closer', CYAN)
    card.metric(2, 'TOP-1 AGREEMENT', f'{m["top1_pct"]:.2f}%', 'Higher is closer')
    card.metric(3, 'PERPLEXITY', f'{m["perplexity"]:.4f}', f'Reference {m["reference_ppl"]:.4f}', CYAN)

    draw_performance(card, captures)
    card.text(77, 887, f'Experts: {model["experts"]} · Dense: {model["dense"]}', 19, MUTED)
    card.footer([f'Fidelity reference: UD-Q8_K_XL + Q8_0 Engram. Scoring: {record["engine"]}, 16,320 tokens.',
                 'KLD compares probability distributions. Top-1 counts matching most-probable tokens.',
                 'Serving rows use actual prompt lengths. VRAM and host RAM are sampled device/system peaks.'])
    card.save(filename)


def main():
    data = load('qwen4-campaign.json')
    ranked = fidelity_ranking(data['records'])
    entries = []
    for kld_rank, top_rank, record in ranked:
        slug = record['model_id']
        model = data['models'][slug]
        title = f'#{kld_rank} · {model["name"]}'
        filename = f'qwen4-fidelity-{slug}.png'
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
