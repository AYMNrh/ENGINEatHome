"""Render the README fidelity cards from the published Qwen4 measurements."""

from html import escape
from tempfile import NamedTemporaryFile
from pathlib import Path
from textwrap import fill

from bench.qwen4.publication import fidelity_ranking
from bench.render_cards import BORDER, CYAN, MUTED, ROOT, WHITE, Card, load


def render_card(model, record, kld_rank, top_rank, count, filename):
    m = record['metrics']
    gpu = model['hardware'].split(',')[0]
    card = Card(model['name'].upper(), f'{gpu} / {model["status"]}', f'{kld_rank:02d}', '05 DEC 2026')
    card.metric(0, 'KLD RANK', f'#{kld_rank} / {count}', f'Top-1 rank #{top_rank} of {count}')
    card.metric(1, 'MEAN KLD', f'{m["kld"]:.5f}', 'Lower is closer', CYAN)
    card.metric(2, 'TOP-1 AGREEMENT', f'{m["top1_pct"]:.2f}%', 'Higher is closer')
    card.metric(3, 'PERPLEXITY', f'{m["perplexity"]:.4f}', f'Reference {m["reference_ppl"]:.4f}', CYAN)

    card.rect((52, 367, 949, 862), outline=BORDER)
    card.rect((975, 367, 1548, 862), outline=BORDER)
    card.text(77, 389, 'WEIGHT PRECISION', 26, WHITE, True)
    card.text(1000, 389, 'EVALUATION', 26, WHITE, True)

    for i, (label, value) in enumerate((('ROUTED EXPERTS', model['experts']), ('DENSE WEIGHTS', model['dense']),
                                       ('ENGRAM', record['engram']))):
        y = 455 + i * 127
        card.text(77, y, label, 21, MUTED)
        card.text(77, y + 34, fill(value, 56), 24, WHITE, width=847)

    for i, (label, value) in enumerate((('REFERENCE WEIGHTS', 'UD-Q8_K_XL + Q8_0 Engram'),
                                       ('SCORING ENGINE', record['engine']), ('SCORED TOKENS', '16,320 across 64 chunks'))):
        y = 455 + i * 127
        card.text(1000, y, label, 21, MUTED)
        card.text(1000, y + 34, value, 24, WHITE, width=522)

    card.footer(['KLD measures distribution fidelity to a quantized reference on the campaign corpus.',
                 'Top-1 counts matching most-probable tokens. Perplexity is measured on the same corpus.',
                 'These metrics do not measure coding ability or serving throughput.'])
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
        render_card(model, record, kld_rank, top_rank, len(ranked), filename)
        m = record['metrics']
        alt = (f'{title}. Mean KLD {m["kld"]:.5f}, top-1 {m["top1_pct"]:.2f}% (rank {top_rank}), '
               f'perplexity {m["perplexity"]:.4f}')
        image = f'[![{alt}](docs/assets/{filename})](docs/models/{slug}.md)'
        if kld_rank != 1:
            image = f'<details>\n<summary>{escape(title)}</summary>\n\n{image}\n\n</details>'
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
