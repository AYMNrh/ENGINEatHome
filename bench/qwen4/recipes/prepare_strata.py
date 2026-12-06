"""Render a captured benchmark configuration and print the local Strata command."""

import argparse
import json
from pathlib import Path
import shlex

from serving.strata_config import resolve_config


if __name__ == '__main__':
    captures = json.loads(Path(__file__).with_name('strata-runs.json').read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', choices=sorted(captures))
    parser.add_argument('--root', required=True, type=Path, help='Local llm directory or Windows benchmark root')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    config = resolve_config(captures[args.capture], args.root)
    Path(config['log']).parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(config, output, indent=2)
        output.write('\n')
    terminal = Path(config['cwd'])
    print(shlex.join(['python', (terminal / 'serve/server.py').as_posix(), '--engine', 'strata', '--config',
                      args.output.resolve().as_posix(), '--host', '127.0.0.1', '--port', str(config['port']),
                      '--tokenizer', config['tokenizer']]))
