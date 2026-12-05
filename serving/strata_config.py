"""Resolve a checked-in Strata launch configuration against a local file root."""

import argparse
import json
from pathlib import Path


def load_config(template, root):
    return resolve_config(json.loads(Path(template).read_text(encoding='utf-8')), root)


def resolve_config(config, root):
    placeholder = '${LLM_ROOT}/'
    root = Path(root).expanduser().resolve()

    def resolve(value):
        if isinstance(value, str) and value.startswith(placeholder):
            return (root / value.removeprefix(placeholder)).as_posix()
        return value

    config = dict(config)
    for key in ('exe', 'cwd', 'tokenizer', 'log'):
        config[key] = resolve(config[key])
    for key in ('args', 'lib_dirs'):
        if key in config:
            config[key] = [resolve(value) for value in config[key]]
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('template', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--root', type=Path, default=Path.home() / 'llm')
    args = parser.parse_args()
    args.output.write_text(json.dumps(load_config(args.template, args.root), indent=2) + '\n', encoding='utf-8')
